from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("output/opler_replication_panel.csv")
OUT_PATH = Path("output/data_audit_summary.txt")

df = pd.read_csv(DATA_PATH)
num_df = df.select_dtypes(include=[np.number])

lines = []
lines.append("=== OPLER REPLICATION PANEL: DATA AUDIT ===\n")
lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
lines.append(f"Exact duplicate rows: {df.duplicated().sum():,}")

# Check for common firm-year duplicate keys automatically
id_cols = [c for c in df.columns if c.lower() in {"ticker", "simfinid", "gvkey", "firm_id"}]
yr_cols = [c for c in df.columns if c.lower() in {"fiscal year", "fiscal_year", "year", "fyear"}]
if id_cols and yr_cols:
    key = [id_cols[0], yr_cols[0]]
    lines.append(f"Duplicate ({key[0]}, {key[1]}) pairs: {df.duplicated(subset=key).sum():,}")

if yr_cols:
    lines.append(f"\n--- Observations by {yr_cols[0]} ---")
    lines.append(df[yr_cols[0]].value_counts(dropna=False).sort_index().to_string())

lines.append("\n--- Missing Values & Inf Counts ---")
missing = df.isna().sum()
missing_pct = (df.isna().mean() * 100).round(2)
inf_counts = num_df.apply(lambda s: np.isinf(s).sum()).reindex(df.columns, fill_value=0)
audit_tbl = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": missing,
    "missing_%": missing_pct,
    "inf_count": inf_counts,
})
lines.append(audit_tbl.to_string())

lines.append("\n--- Numeric Distribution (with 1%, 5%, 95%, 99% tails) ---")
desc = num_df.replace([np.inf, -np.inf], np.nan).describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
).T
lines.append(desc.round(4).to_string())

OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"Saved audit summary to {OUT_PATH}")