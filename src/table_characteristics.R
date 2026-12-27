# =========================================================================
# 1. SETUP & DATA LOADING
# =========================================================================
library(plm)          # Load plm BEFORE tidyverse so dplyr::lag/between aren't masked
library(tidyverse)
library(fixest)
library(modelsummary)
library(gt)
library(broom)
library(patchwork)

# Load already-winsorized panel exported by src/simfin_pipeline.py
df <- read_csv("output/opler_replication_panel.csv", show_col_types = FALSE) %>%
  mutate(
    Ticker   = as.factor(Ticker),
    Year     = as.integer(Year),
    Sector   = as.factor(Sector),
    Industry = as.factor(Industry)
  )

min_yr  <- min(df$Year, na.rm = TRUE)
max_yr  <- max(df$Year, na.rm = TRUE)
n_years <- n_distinct(df$Year)

var_labels <- c(
  "MB_Ratio"         = "Market-to-Book Ratio",
  "Size"             = "Firm Size (Log Real Assets)",
  "CF_Ratio"         = "Cash Flow / Net Assets",
  "Leverage"         = "Total Leverage",
  "NWC_Ratio"        = "Net Working Capital / Net Assets",
  "CapEx_Ratio"      = "Capital Expenditures / Net Assets",
  "RD_Ratio"         = "R&D / Sales",
  "Dividend_Dummy"   = "Dividend Payer Indicator",
  "Ind_CF_Vol"       = "Industry Cash Flow Volatility",
  "Regulation_Dummy" = "Regulated Industry Indicator",
  "(Intercept)"      = "Constant"
)

bks_var_labels <- c(
  "MB_Ratio"         = "Market-to-Book Ratio",
  "Size"             = "Firm Size (Log Real Assets)",
  "CF_Assets"        = "Cash Flow / Total Assets",
  "CF_Ratio"         = "Cash Flow / Net Assets",
  "Leverage"         = "Total Leverage",
  "NWC_TA"           = "Net Working Capital / Total Assets",
  "NWC_Ratio"        = "Net Working Capital / Net Assets",
  "CapEx_TA"         = "Capital Expenditures / Total Assets",
  "CapEx_Ratio"      = "Capital Expenditures / Net Assets",
  "RD_TA"            = "R&D / Total Assets",
  "RD_Ratio"         = "R&D / Sales",
  "Dividend_Dummy"   = "Dividend Payer Indicator",
  "Ind_CF_Vol"       = "Industry Cash Flow Volatility",
  "Regulation_Dummy" = "Regulated Industry Indicator"
)

# =========================================================================
# 2. TABLE 1: OPLER ET AL. UNIVARIATE QUARTILES (CLUSTERED T-STATS)
# =========================================================================
df_quartiles <- df %>%
  group_by(Year) %>%
  mutate(Cash_Quartile = ntile(Cash_Ratio, 4)) %>%
  ungroup()

table1_vars <- c(
  "Cash_Ratio"       = "Cash / Net Assets",
  "Log_Cash_Ratio"   = "Log (Cash / Net Assets)",
  "Cash_TA"          = "Cash / Total Assets (BKS 2009)",
  "MB_Ratio"         = "Market-to-Book Ratio",
  "Size"             = "Firm Size (Log Real Assets)",
  "CF_Ratio"         = "Cash Flow / Net Assets",
  "NWC_Ratio"        = "Net Working Capital / Net Assets",
  "CapEx_Ratio"      = "Capital Expenditures / Net Assets",
  "Leverage"         = "Total Leverage",
  "RD_Ratio"         = "R&D / Sales",
  "Dividend_Dummy"   = "Dividend Payer Indicator",
  "Ind_CF_Vol"       = "Industry Cash Flow Volatility",
  "Regulation_Dummy" = "Regulated Industry Indicator"
)

table1_data <- map_dfr(names(table1_vars), function(v) {
  q_stats <- df_quartiles %>%
    group_by(Cash_Quartile) %>%
    summarise(
      cell = sprintf("%.3f<br>[%.3f]", mean(.data[[v]], na.rm = TRUE), median(.data[[v]], na.rm = TRUE)),
      .groups = "drop"
    ) %>%
    pivot_wider(names_from = Cash_Quartile, values_from = cell, names_prefix = "Q")

  df_q14 <- df_quartiles %>%
    filter(Cash_Quartile %in% c(1, 4)) %>%
    mutate(Is_Q4 = ifelse(Cash_Quartile == 4, 1, 0))

  # Cluster Industry CF Volatility at the Industry level since it has zero within-industry variation
  cl_formula <- if (v %in% c("Ind_CF_Vol", "Regulation_Dummy")) ~Industry else ~Ticker
  diff_mod   <- feols(as.formula(paste(v, "~ Is_Q4")), data = df_q14, cluster = cl_formula)
  diff_res   <- tidy(diff_mod) %>% filter(term == "Is_Q4")

  diff_m <- diff_res$estimate
  t_val  <- diff_res$statistic
  p_val  <- diff_res$p.value

  stars <- case_when(
    p_val < 0.01 ~ "***",
    p_val < 0.05 ~ "**",
    p_val < 0.10 ~ "*",
    TRUE         ~ ""
  )

  tibble(
    Variable         = table1_vars[[v]],
    Q1               = q_stats$Q1,
    Q2               = q_stats$Q2,
    Q3               = q_stats$Q3,
    Q4               = q_stats$Q4,
    `Diff (Q4 - Q1)` = sprintf("%.3f%s", diff_m, stars),
    `t-statistic`    = sprintf("(%.2f)", t_val)
  )
})

table1_gt <- table1_data %>%
  gt() %>%
  fmt_markdown(columns = c(Q1, Q2, Q3, Q4)) %>%
  tab_header(
    title    = md("**Table 1: Firm Characteristics by Cash / Net Assets Quartiles**"),
    subtitle = sprintf("Means and [medians] across annual cash ratio quartiles with clustered Q4 vs. Q1 t-statistics (%d–%d, N = %s)",
                       min_yr, max_yr, format(nrow(df), big.mark = ","))
  ) %>%
  tab_spanner(
    label   = "Cash / Net Assets Quartiles (Annual Sorts)",
    columns = c(Q1, Q2, Q3, Q4)
  ) %>%
  tab_spanner(
    label   = "Q4 vs. Q1 Comparison",
    columns = c(`Diff (Q4 - Q1)`, `t-statistic`)
  ) %>%
  cols_label(
    Q1 = "First Quartile",
    Q2 = "Second Quartile",
    Q3 = "Third Quartile",
    Q4 = "Fourth Quartile"
  ) %>%
  cols_align(align = "center", columns = -Variable) %>%
  tab_source_note(
    source_note = md("*Notes:* Medians are reported in brackets `[ ]` beneath sample means. *t*-statistics in parentheses test the equality of Q4 and Q1 means, clustered at the firm level for firm-varying metrics and at the industry level for Industry Cash Flow Volatility and the Regulated Industry Indicator. *** p < 0.01, ** p < 0.05, * p < 0.10.")
  ) %>%
  opt_table_font(font = "Times New Roman") %>%
  tab_options(
    heading.align             = "left",
    column_labels.font.weight = "bold",
    table.border.top.color    = "black",
    table.border.bottom.color = "black",
    data_row.padding          = px(6)
  )

print(table1_gt)
gtsave(table1_gt, "output/Table1_Quartile_Characteristics.html")

# =========================================================================
# 3. TABLE 2: PRIMARY OPLER (1999) MULTIVARIATE REGRESSIONS (NET ASSETS)
# =========================================================================
fm_formula <- Log_Cash_Ratio ~ MB_Ratio + Size + CF_Ratio + Leverage + NWC_Ratio +
  CapEx_Ratio + RD_Ratio + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy

model_ols_yr  <- feols(
  Log_Cash_Ratio ~ MB_Ratio + Size + CF_Ratio + Leverage + NWC_Ratio +
    CapEx_Ratio + RD_Ratio + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy | Year,
  data = df, cluster = ~Ticker
)
model_ols_sec <- feols(
  Log_Cash_Ratio ~ MB_Ratio + Size + CF_Ratio + Leverage + NWC_Ratio +
    CapEx_Ratio + RD_Ratio + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy | Year + Sector,
  data = df, cluster = ~Ticker
)
model_fm <- pmg(fm_formula, data = df, index = c("Year", "Ticker"))
model_fe <- feols(
  Log_Cash_Ratio ~ MB_Ratio + Size + CF_Ratio + Leverage + NWC_Ratio +
    CapEx_Ratio + RD_Ratio + Dividend_Dummy | Ticker + Year,
  data = df, cluster = ~Ticker
)

n_singletons <- nrow(df) - nobs(model_fe)

tidy.pmg <- function(x, ...) {
  est   <- coef(x)
  se    <- sqrt(diag(vcov(x)))
  t_val <- est / se
  df_fm <- max(1, length(unique(index(x)[[1]])) - 1)
  p_val <- 2 * pt(-abs(t_val), df = df_fm)
  tibble(
    term      = names(est),
    estimate  = unname(est),
    std.error = unname(se),
    statistic = unname(t_val),
    p.value   = unname(p_val)
  )
}

glance.pmg <- function(x, ...) {
  mf <- as.data.frame(model.frame(x))
  mf$.fm_year <- index(x)[[1]]
  f_lm <- formula(terms(x))

  annual_r2 <- mf %>%
    group_by(.fm_year) %>%
    group_map(~ {
      fit <- lm(f_lm, data = .x)
      s   <- summary(fit)
      tibble(r2 = s$r.squared, adj_r2 = s$adj.r.squared)
    }) %>%
    bind_rows()

  tibble(
    nobs          = length(x$residuals),
    r.squared     = mean(annual_r2$r2, na.rm = TRUE),
    adj.r.squared = mean(annual_r2$adj_r2, na.rm = TRUE)
  )
}

extra_rows_t2 <- tribble(
  ~term,                  ~`(1) Pooled OLS (Year FE)`, ~`(2) Pooled OLS (Year & Sector FE)`, ~`(3) Fama-MacBeth`, ~`(4) Firm & Year FE`,
  "Within R2",            sprintf("%.3f", unname(r2(model_ols_yr, "wr2"))), sprintf("%.3f", unname(r2(model_ols_sec, "wr2"))), "—", sprintf("%.3f", unname(r2(model_fe, "wr2"))),
  "Firm Fixed Effects",   "No",                        "No",                                 "No",                "Yes",
  "Sector Fixed Effects", "No",                        "Yes",                                "No",                "No",
  "Year Fixed Effects",   "Yes",                       "Yes",                                "Annual Cross-Sect", "Yes",
  "SE / t-stat Spec",     "Clustered (Firm)",          "Clustered (Firm)",                   "Fama-MacBeth",      "Clustered (Firm)"
)

table2_gt <- modelsummary(
  list(
    "(1) Pooled OLS (Year FE)"          = model_ols_yr,
    "(2) Pooled OLS (Year & Sector FE)" = model_ols_sec,
    "(3) Fama-MacBeth"                  = model_fm,
    "(4) Firm & Year FE"                = model_fe
  ),
  statistic = "({statistic})",
  coef_map  = var_labels,
  stars     = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_map   = c("nobs", "r.squared", "adj.r.squared"),
  add_rows  = extra_rows_t2,
  output    = "gt",
  title     = md("**Table 2: Multivariate Determinants of Corporate Cash Holdings (Dep. Var: Log Cash / Net Assets)**"),
  notes     = sprintf(
    "t-statistics are reported in parentheses beneath coefficient estimates (following Opler et al., 1999). Columns (1), (2), and (4) report standard errors clustered by firm. Column (3) reports Fama-MacBeth (1973) mean slopes across %d annual cross-sections (df = %d; finite-T caveat applies without Newey-West adjustment). Column (4) omits Industry Cash Flow Volatility and the Regulated Industry Indicator because both are time-invariant at the firm level, and drops %d singleton firm observations to avoid fixed-effects degrees-of-freedom bias.",
    n_years, n_years - 1, n_singletons
  )
) %>%
  opt_table_font(font = "Times New Roman") %>%
  tab_options(
    heading.align             = "left",
    column_labels.font.weight = "bold",
    table.border.top.color    = "black",
    table.border.bottom.color = "black"
  )

print(table2_gt)
gtsave(table2_gt, "output/Table2_Multivariate_Regressions.html")

# =========================================================================
# 4. TABLE 3: BKS (2009) TOTAL-ASSETS ROBUSTNESS & COMMON-SAMPLE PARITY
# =========================================================================
df_nonsingleton <- df %>%
  group_by(Ticker) %>%
  filter(n() >= 2) %>%
  ungroup()

bks_ols_yr <- feols(
  Cash_TA ~ MB_Ratio + Size + CF_Assets + Leverage + NWC_TA +
    CapEx_TA + RD_TA + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy | Year,
  data = df, cluster = ~Ticker
)
bks_ols_sec <- feols(
  Cash_TA ~ MB_Ratio + Size + CF_Assets + Leverage + NWC_TA +
    CapEx_TA + RD_TA + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy | Year + Sector,
  data = df, cluster = ~Ticker
)
bks_fe <- feols(
  Cash_TA ~ MB_Ratio + Size + CF_Assets + Leverage + NWC_TA +
    CapEx_TA + RD_TA + Dividend_Dummy | Ticker + Year,
  data = df, cluster = ~Ticker
)
opler_common_ols <- feols(
  Log_Cash_Ratio ~ MB_Ratio + Size + CF_Ratio + Leverage + NWC_Ratio +
    CapEx_Ratio + RD_Ratio + Dividend_Dummy + Ind_CF_Vol + Regulation_Dummy | Year,
  data = df_nonsingleton, cluster = ~Ticker
)

extra_rows_t3 <- tribble(
  ~term,                  ~`(1) BKS OLS (Year FE)`, ~`(2) BKS OLS (Year & Sector FE)`, ~`(3) BKS Firm & Year FE`, ~`(4) Opler Common-Sample OLS`,
  "Dependent Variable",   "Cash / Total Assets",     "Cash / Total Assets",              "Cash / Total Assets",     "Log (Cash / Net Assets)",
  "Within R2",            sprintf("%.3f", unname(r2(bks_ols_yr, "wr2"))), sprintf("%.3f", unname(r2(bks_ols_sec, "wr2"))), sprintf("%.3f", unname(r2(bks_fe, "wr2"))), sprintf("%.3f", unname(r2(opler_common_ols, "wr2"))),
  "Firm Fixed Effects",   "No",                      "No",                               "Yes",                     "No",
  "Sector Fixed Effects", "No",                      "Yes",                              "No",                      "No",
  "Year Fixed Effects",   "Yes",                     "Yes",                              "Yes",                     "Yes",
  "SE Spec",              "Clustered (Firm)",        "Clustered (Firm)",                 "Clustered (Firm)",        "Clustered (Firm)"
)

table3_gt <- modelsummary(
  list(
    "(1) BKS OLS (Year FE)"          = bks_ols_yr,
    "(2) BKS OLS (Year & Sector FE)" = bks_ols_sec,
    "(3) BKS Firm & Year FE"         = bks_fe,
    "(4) Opler Common-Sample OLS"    = opler_common_ols
  ),
  statistic = "({statistic})",
  coef_map  = bks_var_labels,
  stars     = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  gof_map   = c("nobs", "r.squared", "adj.r.squared"),
  add_rows  = extra_rows_t3,
  output    = "gt",
  title     = md("**Table 3: Bates, Kahle, & Stulz (2009) Total-Assets Scaling & Common-Sample Robustness**"),
  notes     = sprintf(
    "Columns (1)–(3) re-estimate the cash specification using Bates, Kahle, & Stulz (2009) Total-Assets scaling (Cash / Total Assets, Cash Flow / Total Assets, NWC / Total Assets, CapEx / Total Assets, and R&D / Total Assets) to isolate 1/NetAssets denominator convexity. Column (4) restricts the Opler (1999) Pooled OLS (Year FE) model to the exact non-singleton sample (N = %s) used in Column (4) of Table 2. All standard errors are clustered by firm.",
    format(nrow(df_nonsingleton), big.mark = ",")
  )
) %>%
  opt_table_font(font = "Times New Roman") %>%
  tab_options(
    heading.align             = "left",
    column_labels.font.weight = "bold",
    table.border.top.color    = "black",
    table.border.bottom.color = "black"
  )

print(table3_gt)
gtsave(table3_gt, "output/Table3_BKS_Robustness.html")

# =========================================================================
# 5. DATA VISUALIZATION IN R
# =========================================================================
t_crit_fm <- qt(0.975, df = max(1, n_years - 1))

coef_df <- bind_rows(
  tidy(model_ols_yr, conf.int = TRUE)  %>% mutate(Model = "Pooled OLS (Year FE)"),
  tidy(model_ols_sec, conf.int = TRUE) %>% mutate(Model = "Pooled OLS (Year & Sector FE)"),
  tidy.pmg(model_fm) %>%
    mutate(conf.low  = estimate - t_crit_fm * std.error,
           conf.high = estimate + t_crit_fm * std.error,
           Model     = "Fama-MacBeth"),
  tidy(model_fe, conf.int = TRUE)      %>% mutate(Model = "Firm & Year FE")
) %>%
  filter(term != "(Intercept)") %>%
  mutate(
    Clean_Term = unname(var_labels[term]),
    Model      = factor(
      Model,
      levels = c("Pooled OLS (Year FE)", "Pooled OLS (Year & Sector FE)", "Fama-MacBeth", "Firm & Year FE")
    )
  )

# Rescale Industry CF Volatility in Panel A to "per +0.10 SD" (divide by 10) for x-axis readability
plot_coef_df <- coef_df %>%
  mutate(
    Clean_Term = ifelse(term == "Ind_CF_Vol", "Industry CF Volatility (per +0.10 SD)", Clean_Term),
    estimate   = ifelse(term == "Ind_CF_Vol", estimate / 10, estimate),
    conf.low   = ifelse(term == "Ind_CF_Vol", conf.low / 10, conf.low),
    conf.high  = ifelse(term == "Ind_CF_Vol", conf.high / 10, conf.high)
  )

p_forest <- ggplot(plot_coef_df, aes(x = estimate, y = reorder(Clean_Term, estimate), color = Model, shape = Model)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray40", linewidth = 0.6) +
  geom_errorbar(aes(xmin = conf.low, xmax = conf.high),
                width = 0.25, orientation = "y",
                position = position_dodge(width = 0.65), linewidth = 0.65) +
  geom_point(size = 2.5, position = position_dodge(width = 0.65)) +
  scale_color_manual(values = c("#1b4f72", "#2874a6", "#d35400", "#117864")) +
  labs(
    title    = "A. Multivariate Determinants of Log Cash Holdings",
    subtitle = "Point estimates and 95% CIs across specifications (Industry CF Volatility scaled per +0.10 SD)",
    x        = "Estimated Coefficient (Dep. Var: Log Cash / Net Assets)",
    y        = NULL,
    color    = "Specification",
    shape    = "Specification"
  ) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2)) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title       = element_text(face = "bold", size = 12),
    legend.position  = "bottom",
    panel.grid.minor = element_blank()
  )

p_quartiles <- df_quartiles %>%
  group_by(Cash_Quartile) %>%
  summarise(
    `Market-to-Book Ratio`   = mean(MB_Ratio, na.rm = TRUE),
    `R&D / Sales`            = mean(RD_Ratio, na.rm = TRUE),
    `Industry CF Volatility` = mean(Ind_CF_Vol, na.rm = TRUE),
    `Total Leverage`         = mean(Leverage, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_longer(-Cash_Quartile, names_to = "Metric", values_to = "Mean_Value") %>%
  mutate(Metric = factor(Metric, levels = c("Market-to-Book Ratio", "R&D / Sales", "Industry CF Volatility", "Total Leverage"))) %>%
  ggplot(aes(x = factor(Cash_Quartile, labels = c("Q1\n(Low Cash)", "Q2", "Q3", "Q4\n(High Cash)")),
             y = Mean_Value, group = Metric, color = Metric)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  facet_wrap(~Metric, scales = "free_y", ncol = 1) +
  scale_color_manual(values = c("#6c3483", "#d35400", "#117864", "#1b4f72")) +
  labs(
    title    = "B. Firm Characteristics Across Cash Quartiles",
    subtitle = "Precautionary & growth proxies rise while\nleverage falls across cash quartiles",
    x        = "Annual Cash / Net Assets Quartile",
    y        = "Sample Mean"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title       = element_text(face = "bold", size = 12),
    plot.subtitle    = element_text(size = 10),
    strip.text       = element_text(face = "bold", size = 10),
    legend.position  = "none",
    panel.grid.minor = element_blank(),
    plot.margin      = margin(5.5, 14, 5.5, 5.5)
  )

combined_plot <- p_forest + p_quartiles + plot_layout(widths = c(1.65, 1))

print(combined_plot)
ggsave("output/Opler_Replication_Visuals.png", combined_plot, width = 14, height = 7.5, dpi = 300, bg = "white")

# =========================================================================
# 6. APPENDIX TABLE: EXPLICIT REGRESSION STATISTICS
# =========================================================================
stats_table_data <- coef_df %>%
  select(Clean_Term, Model, estimate, statistic, p.value) %>%
  pivot_wider(
    names_from  = Model,
    values_from = c(estimate, statistic, p.value),
    names_glue  = "{Model}_{.value}"
  ) %>%
  select(
    Clean_Term,
    `Pooled OLS (Year FE)_estimate`, `Pooled OLS (Year FE)_statistic`, `Pooled OLS (Year FE)_p.value`,
    `Pooled OLS (Year & Sector FE)_estimate`, `Pooled OLS (Year & Sector FE)_statistic`, `Pooled OLS (Year & Sector FE)_p.value`,
    `Fama-MacBeth_estimate`, `Fama-MacBeth_statistic`, `Fama-MacBeth_p.value`,
    `Firm & Year FE_estimate`, `Firm & Year FE_statistic`, `Firm & Year FE_p.value`
  )

fm_gof <- glance.pmg(model_fm)
fit_rows <- tibble(
  Clean_Term = c("Observations", "R2", "Within R2"),
  `Pooled OLS (Year FE)_estimate`             = c(nobs(model_ols_yr),  unname(r2(model_ols_yr, "r2")),  unname(r2(model_ols_yr, "wr2"))),
  `Pooled OLS (Year & Sector FE)_estimate`    = c(nobs(model_ols_sec), unname(r2(model_ols_sec, "r2")), unname(r2(model_ols_sec, "wr2"))),
  `Fama-MacBeth_estimate`                     = c(fm_gof$nobs,         fm_gof$r.squared,                NA_real_),
  `Firm & Year FE_estimate`                   = c(nobs(model_fe),      unname(r2(model_fe, "r2")),      unname(r2(model_fe, "wr2")))
)

appendix_df <- bind_rows(stats_table_data, fit_rows)

appendix_gt <- appendix_df %>%
  gt(rowname_col = "Clean_Term") %>%
  tab_header(
    title    = md("**Appendix Table: Comprehensive Regression Statistics (Opler 1999 Specification)**"),
    subtitle = sprintf("Explicit point estimates, t-statistics, exact p-values, and fit diagnostics (%d–%d)", min_yr, max_yr)
  ) %>%
  tab_spanner(label = "Pooled OLS (Year FE, Firm Clustered)", columns = starts_with("Pooled OLS (Year FE)")) %>%
  tab_spanner(label = "Pooled OLS (Year & Sector FE, Firm Clustered)", columns = starts_with("Pooled OLS (Year & Sector FE)")) %>%
  tab_spanner(label = sprintf("Fama-MacBeth (df = %d)", n_years - 1), columns = starts_with("Fama-MacBeth")) %>%
  tab_spanner(label = "Firm & Year FE (Firm Clustered)", columns = starts_with("Firm & Year FE")) %>%
  cols_label(
    `Pooled OLS (Year FE)_estimate`            = "Estimate",
    `Pooled OLS (Year FE)_statistic`           = "t-stat",
    `Pooled OLS (Year FE)_p.value`             = "p-value",
    `Pooled OLS (Year & Sector FE)_estimate`   = "Estimate",
    `Pooled OLS (Year & Sector FE)_statistic`  = "t-stat",
    `Pooled OLS (Year & Sector FE)_p.value`    = "p-value",
    `Fama-MacBeth_estimate`                    = "Estimate",
    `Fama-MacBeth_statistic`                   = "t-stat",
    `Fama-MacBeth_p.value`                     = "p-value",
    `Firm & Year FE_estimate`                  = "Estimate",
    `Firm & Year FE_statistic`                 = "t-stat",
    `Firm & Year FE_p.value`                   = "p-value"
  ) %>%
  fmt_number(columns = -Clean_Term, rows = !(Clean_Term %in% c("Observations")), decimals = 4) %>%
  fmt_number(columns = ends_with("_estimate"), rows = Clean_Term == "Observations", decimals = 0) %>%
  sub_missing(columns = everything(), missing_text = "—") %>%
  tab_style(
    style     = cell_text(weight = "bold"),
    locations = cells_body(
      columns = `Pooled OLS (Year FE)_p.value`,
      rows    = !is.na(`Pooled OLS (Year FE)_p.value`) & `Pooled OLS (Year FE)_p.value` < 0.05
    )
  ) %>%
  tab_style(
    style     = cell_text(weight = "bold"),
    locations = cells_body(
      columns = `Pooled OLS (Year & Sector FE)_p.value`,
      rows    = !is.na(`Pooled OLS (Year & Sector FE)_p.value`) & `Pooled OLS (Year & Sector FE)_p.value` < 0.05
    )
  ) %>%
  tab_style(
    style     = cell_text(weight = "bold"),
    locations = cells_body(
      columns = `Fama-MacBeth_p.value`,
      rows    = !is.na(`Fama-MacBeth_p.value`) & `Fama-MacBeth_p.value` < 0.05
    )
  ) %>%
  tab_style(
    style     = cell_text(weight = "bold"),
    locations = cells_body(
      columns = `Firm & Year FE_p.value`,
      rows    = !is.na(`Firm & Year FE_p.value`) & `Firm & Year FE_p.value` < 0.05
    )
  ) %>%
  opt_table_font(font = "Times New Roman") %>%
  tab_options(
    heading.align             = "left",
    column_labels.font.weight = "bold",
    table.border.top.color    = "black",
    table.border.bottom.color = "black",
    stub.border.width         = px(1)
  )

print(appendix_gt)
gtsave(appendix_gt, "output/Appendix_Regression_Stats.html")
