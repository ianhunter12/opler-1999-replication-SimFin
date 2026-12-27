# --- 1. SETUP & INITIALIZATION ---
import os

import numpy as np
import pandas as pd
import simfin as sf

project_path = os.getcwd()
simfin_data_dir = os.path.join(project_path, 'data', 'simfin_cache')
output_dir = os.path.join(project_path, 'output')

os.makedirs(output_dir, exist_ok=True)
os.makedirs(simfin_data_dir, exist_ok=True)

# Read API key from environment when available; use 'free' only when reading local cache
api_key = os.getenv('SIMFIN_API_KEY', '').strip() or 'free'
refresh_days = int(os.getenv('SIMFIN_REFRESH_DAYS', '3650'))
sf.set_api_key(api_key)
sf.set_data_dir(simfin_data_dir)

# Include Opler et al. (1999) Market-to-Book using daily share prices (2021-2024 window)
# Note: SimFin us-shareprices-daily begins 2021-01-15, so FY 2020 lacks December year-end prices.
INCLUDE_MARKET_TO_BOOK = True
START_YEAR = 2021 if INCLUDE_MARKET_TO_BOOK else 2020
END_YEAR = 2024

print("Fetching and standardizing financial data from SimFin...")

# --- 2. DATA INGESTION & ENTITY HYGIENE ---
df_inc  = sf.load_income(variant='annual', market='us', refresh_days=refresh_days).reset_index()
df_bal  = sf.load_balance(variant='annual', market='us', refresh_days=refresh_days).reset_index()
df_cf   = sf.load_cashflow(variant='annual', market='us', refresh_days=refresh_days).reset_index()
df_comp = sf.load_companies(market='us', refresh_days=refresh_days).reset_index()
df_ind  = sf.load_industries(refresh_days=refresh_days).reset_index()

# Drop missing tickers before any join to prevent NaN-on-NaN Cartesian matches
df_comp = df_comp[df_comp['Ticker'].notna()].copy()
df_comp = pd.merge(df_comp, df_ind, on='IndustryId', how='left')
df_comp_unique = (
    df_comp
    .sort_values(['SimFinId', 'Ticker'])
    .drop_duplicates(subset=['SimFinId'], keep='first')
    .drop_duplicates(subset=['Ticker'], keep='first')
    .copy()
)

# Word-bounded ADR/ADS/Depositary filter (avoids substring false positives like Broadridge/Madrigal/Gladstone)
# plus exclusion of explicit non-US ISINs while preserving missing-ISIN domestic filings.
adr_pattern = r'\b(?:ADR|ADS)\b'
dep_pattern = r'\b(?:Depositary|Depository)\b'
is_adr_name = (
    df_comp_unique['Company Name'].str.contains(adr_pattern, case=True, na=False, regex=True) |
    df_comp_unique['Company Name'].str.contains(dep_pattern, case=False, na=False, regex=True)
)
is_non_us_isin = df_comp_unique['ISIN'].notna() & (~df_comp_unique['ISIN'].str.startswith('US'))
df_comp_unique = df_comp_unique[~is_adr_name & ~is_non_us_isin].copy()

# Merge statements on permanent entity + fiscal-year + currency keys (omitting Report Date
# from join keys so 52/53-week fiscal-calendar date offsets across statements do not drop firms).
merge_keys = ['SimFinId', 'Ticker', 'Fiscal Year', 'Currency']

bal_cols = merge_keys + [
    'Report Date',
    'Cash, Cash Equivalents & Short Term Investments',
    'Total Current Assets', 'Total Current Liabilities',
    'Short Term Debt', 'Long Term Debt', 'Total Assets', 'Total Equity',
    'Shares (Basic)'
]
inc_cols = merge_keys + [
    'Revenue', 'Operating Income (Loss)', 'Research & Development',
    'Interest Expense, Net', 'Income Tax (Expense) Benefit, Net',
    'Depreciation & Amortization'
]
cf_cols = merge_keys + [
    'Depreciation & Amortization', 'Dividends Paid',
    'Change in Fixed Assets & Intangibles', 'Shares (Basic)'
]

df_bal_sub = (
    df_bal[df_bal['Ticker'].notna()][[c for c in bal_cols if c in df_bal.columns]]
    .rename(columns={'Shares (Basic)': 'Shares_bal'})
    .copy()
)
df_inc_sub = (
    df_inc[df_inc['Ticker'].notna()][[c for c in inc_cols if c in df_inc.columns]]
    .rename(columns={'Depreciation & Amortization': 'DA_inc'})
    .copy()
)
df_cf_sub = (
    df_cf[df_cf['Ticker'].notna()][[c for c in cf_cols if c in df_cf.columns]]
    .rename(columns={'Depreciation & Amortization': 'DA_cf', 'Shares (Basic)': 'Shares_cf'})
    .copy()
)

raw_df = (
    df_bal_sub
    .merge(df_inc_sub, on=merge_keys, how='inner')
    .merge(df_cf_sub, on=merge_keys, how='inner')
    .merge(df_comp_unique[['SimFinId', 'Company Name', 'Sector', 'Industry', 'ISIN']], on='SimFinId', how='inner')
)

n_raw_merged = len(raw_df)
n_raw_firms = raw_df['SimFinId'].nunique()

# Prefer Cash Flow statement D&A (most complete in SimFin), falling back to Income Statement D&A
raw_df['Depreciation & Amortization'] = raw_df['DA_cf'].combine_first(raw_df['DA_inc'])
raw_df['Shares_Basic'] = raw_df['Shares_bal'].combine_first(raw_df['Shares_cf'])

# Filter timeline, exclude Financials (incl. Real Estate / REITs per SIC 6000-6999) and Utilities (SIC 4900-4999)
df = raw_df[raw_df['Fiscal Year'].between(START_YEAR, END_YEAR)].copy()
n_window = len(df)
n_window_firms = df['SimFinId'].nunique()

df = df[~df['Sector'].isin(['Financial Services', 'Utilities', 'Real Estate'])].copy()
n_non_fin_util_re = len(df)
n_non_fin_util_re_firms = df['SimFinId'].nunique()

df = df[df['Currency'] == 'USD'].copy()
df['Report Date'] = pd.to_datetime(df['Report Date'])
df = (
    df.rename(columns={'Fiscal Year': 'Year'})
    .sort_values(['SimFinId', 'Year', 'Report Date'])
    .drop_duplicates(subset=['SimFinId', 'Year'], keep='last')
    .copy()
)

# --- 3. SHARE PRICE ALIGNMENT & MARKET-TO-BOOK (OPLER ET AL. 1999) ---
if INCLUDE_MARKET_TO_BOOK:
    df_prices = sf.load_shareprices(variant='daily', market='us', refresh_days=refresh_days).reset_index()
    df_prices['Date'] = pd.to_datetime(df_prices['Date'])
    df_prices = (
        df_prices[['SimFinId', 'Date', 'Close', 'Shares Outstanding']]
        .dropna(subset=['SimFinId', 'Date', 'Close'])
        .sort_values('Date')
    )
    df = df.sort_values('Report Date')
    df = pd.merge_asof(
        df, df_prices,
        left_on='Report Date', right_on='Date',
        by='SimFinId', direction='backward', tolerance=pd.Timedelta('10D')
    )

    # Use daily split-adjusted Shares Outstanding, reconciling isolated 1,000x/split glitches against Shares_Basic
    so_spike = (
        df['Shares Outstanding'].notna() & df['Shares_Basic'].notna() &
        ((df['Shares Outstanding'] / df['Shares_Basic']) >= 500) &
        ((df['Close'] * df['Shares Outstanding']) > 100 * df['Total Assets'])
    )
    so_drop = (
        df['Shares Outstanding'].notna() & df['Shares_Basic'].notna() &
        ((df['Shares Outstanding'] / df['Shares_Basic']) <= 0.005) &
        ((df['Close'] * df['Shares Outstanding']) < 0.01 * df['Total Assets']) &
        (((df['Close'] * df['Shares_Basic']) / df['Total Assets']).between(0.05, 20.0))
    )
    df['Shares_Mkt'] = np.where(
        so_spike | so_drop,
        df['Shares_Basic'],
        df['Shares Outstanding'].combine_first(df['Shares_Basic'])
    )
    print(f"Reconciled daily share-count glitches via Shares_Basic: {int(so_spike.sum())} spikes, {int(so_drop.sum())} drops.")

# --- 4. STRICT ZERO-FILLING & CORE COMPLETENESS SCREENS ---
# Zero-fill ONLY optional/unreported financing, R&D, dividend, interest, and tax lines
zero_fill_cols = [
    'Short Term Debt', 'Long Term Debt',
    'Research & Development', 'Dividends Paid',
    'Interest Expense, Net', 'Income Tax (Expense) Benefit, Net'
]
for col in zero_fill_cols:
    df[col] = df[col].fillna(0.0) if col in df.columns else 0.0

core_required_cols = [
    'Total Assets', 'Cash, Cash Equivalents & Short Term Investments',
    'Total Current Assets', 'Total Current Liabilities',
    'Revenue', 'Operating Income (Loss)', 'Depreciation & Amortization',
    'Change in Fixed Assets & Intangibles', 'Total Equity', 'Industry'
]
if INCLUDE_MARKET_TO_BOOK:
    core_required_cols.extend(['Close', 'Shares_Mkt'])

n_before_core = len(df)
df = df.dropna(subset=core_required_cols).copy()
n_after_core = len(df)

df['Cash']      = df['Cash, Cash Equivalents & Short Term Investments']
df['OpIncome']  = df['Operating Income (Loss)']
df['DA']        = df['Depreciation & Amortization'].abs()
df['NetAssets'] = df['Total Assets'] - df['Cash']
if INCLUDE_MARKET_TO_BOOK:
    df['Mkt_Cap'] = df['Close'] * df['Shares_Mkt']

# Standard Corporate Finance Screens
df = df[
    (df['Cash'] > 0) &
    (df['Total Assets'] >= 1e7) &
    (df['Revenue'] >= 1e6) &
    (df['NetAssets'] >= 0.05 * df['Total Assets'])
].copy()
if INCLUDE_MARKET_TO_BOOK:
    df = df[(df['Close'] > 0) & (df['Shares_Mkt'] > 0) & (df['Mkt_Cap'] > 0)].copy()
n_after_cf_screens = len(df)

# Objective Data-Hygiene Screens for SimFin 1,000x Unit Mismatches, Corrupted Debt, & Hyperinflated FX
df['ta_min_firm'] = df.groupby('SimFinId')['Total Assets'].transform('min')
hygiene_mask = (
    (df['Long Term Debt'] >= 0) &
    (df['Short Term Debt'] >= 0) &
    ((df['Revenue'] / df['Total Assets']) <= 50.0) &
    ((df['DA'] / df['Total Assets']) <= 5.0) &
    (df['Total Assets'] <= 1.5e12) &
    (df['Revenue'] <= 1e12)
)
if INCLUDE_MARKET_TO_BOOK:
    hygiene_mask = hygiene_mask & ~((df['Total Assets'] / df['ta_min_firm'] >= 100.0) & ((df['Total Assets'] / df['Mkt_Cap']) > 100.0))

n_dropped_hygiene = int((~hygiene_mask).sum())
df = df[hygiene_mask].drop(columns=['ta_min_firm']).copy()

# --- 5. VARIABLE CONSTRUCTION (OPLER ET AL. 1999 PRIMARY + BKS 2009 ROBUSTNESS) ---
# Official BLS CPI-U Annual Averages (All Urban Consumers, NSA, 1982-84=100), rebased to END_YEAR = 1.00
cpi_index = {
    2020: 258.811,
    2021: 270.970,
    2022: 292.655,
    2023: 304.702,
    2024: 313.689
}
df['CPI_Deflator'] = df['Year'].map(cpi_index) / cpi_index[END_YEAR]
df['Real_Assets']  = df['Total Assets'] / df['CPI_Deflator']

# Primary Opler et al. (1999) Variables (Net-Assets scaling where defined by Opler 1999)
df['Cash_Ratio']   = df['Cash'] / df['NetAssets']
df['Size']         = np.log(df['Real_Assets'])

df['Int_Exp']      = (-df['Interest Expense, Net']).clip(lower=0.0)
df['Taxes']        = -df['Income Tax (Expense) Benefit, Net']
df['Div_Paid']     = (-df['Dividends Paid']).clip(lower=0.0)
df['Opler_CF']     = df['OpIncome'] + df['DA'] - df['Int_Exp'] - df['Taxes'] - df['Div_Paid']
df['CF_Ratio']     = df['Opler_CF'] / df['NetAssets']

df['Total_Debt']   = df['Long Term Debt'] + df['Short Term Debt']
df['Leverage']     = df['Total_Debt'] / df['Total Assets']

# Domain cap at 1.0 (100% of Revenue) to prevent extreme pre-revenue biotech leverage points
df['RD_Ratio']       = (df['Research & Development'].abs() / df['Revenue']).clip(upper=1.0)
df['Dividend_Dummy'] = np.where(df['Dividends Paid'] < 0, 1, 0)
df['NWC_Ratio']      = ((df['Total Current Assets'] - df['Cash']) - df['Total Current Liabilities']) / df['NetAssets']
df['CapEx_Ratio']    = (-df['Change in Fixed Assets & Intangibles']).clip(lower=0.0) / df['NetAssets']

if INCLUDE_MARKET_TO_BOOK:
    # Exact Opler et al. (1999) asset Market-to-Book = (Book Assets - Book Equity + Market Equity) / Book Assets
    df['MB_Ratio'] = (df['Total Assets'] - df['Total Equity'] + df['Mkt_Cap']) / df['Total Assets']

# Bates, Kahle, & Stulz (2009) Total-Assets-scaled variables for robustness comparison
df['Cash_TA']   = df['Cash'] / df['Total Assets']
df['CF_Assets'] = df['Opler_CF'] / df['Total Assets']
df['NWC_TA']    = ((df['Total Current Assets'] - df['Cash']) - df['Total Current Liabilities']) / df['Total Assets']
df['CapEx_TA']  = (-df['Change in Fixed Assets & Intangibles']).clip(lower=0.0) / df['Total Assets']
df['RD_TA']     = df['Research & Development'].abs() / df['Total Assets']

# Legacy regulated transport/telecom industries matching SimFin's actual industry taxonomy
# (Utilities already excluded; note these industries were largely deregulated in 1978-1982)
reg_keywords = r'Airlines|Transportation & Logistics|Communication Services'
df['Regulation_Dummy'] = np.where(
    df['Industry'].str.contains(reg_keywords, case=False, na=False),
    1, 0
)

# --- 6. ANNUAL CROSS-SECTIONAL WINSORIZATION (1% AND 99% TAILS) ---
def winsorize_series(s, lower=0.01, upper=0.99):
    return s.clip(lower=s.quantile(lower), upper=s.quantile(upper))

# Note: RD_Ratio already applies an explicit domain cap at 1.0 (>7% of sample) and is not double-winsorized
vars_to_winsorize = [
    'Cash_Ratio', 'Cash_TA', 'CF_Ratio', 'CF_Assets',
    'Leverage', 'NWC_Ratio', 'NWC_TA', 'CapEx_Ratio', 'CapEx_TA', 'RD_TA'
]
if INCLUDE_MARKET_TO_BOOK:
    vars_to_winsorize.append('MB_Ratio')

for col in vars_to_winsorize:
    df[col] = df.groupby('Year')[col].transform(winsorize_series)

# Compute Log_Cash_Ratio AFTER winsorizing Cash_Ratio for exact mathematical consistency
df['Log_Cash_Ratio'] = np.log(df['Cash_Ratio'])

# --- 7. INDUSTRY CASH FLOW VOLATILITY (2-STEP METHOD USING ASSET-SCALED CF) ---
firm_cf_vol = (
    df.groupby(['SimFinId', 'Industry'])['CF_Assets']
    .agg(firm_sd='std', n_obs='count')
    .reset_index()
)
firm_cf_vol = firm_cf_vol[firm_cf_vol['n_obs'] >= 3]

industry_risk = (
    firm_cf_vol.groupby('Industry')['firm_sd']
    .mean()
    .reset_index()
    .rename(columns={'firm_sd': 'Ind_CF_Vol'})
)
df = pd.merge(df, industry_risk, on='Industry', how='left')

sector_risk = df.groupby('Sector')['Ind_CF_Vol'].transform('mean')
df['Ind_CF_Vol'] = df['Ind_CF_Vol'].fillna(sector_risk)

# --- 8. FINAL FILTER, WATERFALL SUMMARY & EXPORT ---
required_vars = [
    'Cash_Ratio', 'Log_Cash_Ratio', 'Cash_TA', 'Size', 'CF_Ratio', 'CF_Assets',
    'Leverage', 'NWC_Ratio', 'NWC_TA', 'CapEx_Ratio', 'CapEx_TA', 'RD_Ratio', 'RD_TA',
    'Dividend_Dummy', 'Ind_CF_Vol', 'Regulation_Dummy', 'Sector', 'Industry',
    'Ticker', 'SimFinId', 'Year'
]
if INCLUDE_MARKET_TO_BOOK:
    required_vars.append('MB_Ratio')

final_df = df.dropna(subset=required_vars).sort_values(['Ticker', 'Year']).copy()

export_path = os.path.join(output_dir, 'opler_replication_panel.csv')
final_df.to_csv(export_path, index=False)

print("\n--- Sample Construction Waterfall ---")
print(f"1. Raw merged annual statements (all yrs, US/ADR cleaned): {n_raw_merged:,} rows ({n_raw_firms:,} firms)")
print(f"2. Restricted to {START_YEAR}-{END_YEAR}: {n_window:,} rows ({n_window_firms:,} firms)")
print(f"3. Excl. Financials, Utilities & Real Estate: {n_non_fin_util_re:,} rows ({n_non_fin_util_re_firms:,} firms)")
print(f"4. Core balance/income/CF/price non-null: {n_after_core:,} rows (dropped {n_before_core - n_after_core:,})")
print(f"5. Standard size/cash/net-assets screens: {n_after_cf_screens:,} rows")
print(f"6. Objective data-hygiene drops (neg debt / 1000x / FX): {n_dropped_hygiene:,} rows")
print(f"7. Final already-winsorized panel: {len(final_df):,} firm-years across {final_df['SimFinId'].nunique():,} unique firms")
print(f"Years covered: {final_df['Year'].min()} to {final_df['Year'].max()}")
print(f"Saved already-winsorized panel to: {export_path}")
