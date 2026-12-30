"""Build the clean annual predictor panel for Welch and Goyal (2008).

    python build_data.py data/PredictorData.xls data/panel.csv

Input is Amit Goyal's PredictorData workbook ("Original data (up to 2005)").
Rows are calendar years and every column is dated to the year it is observed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
RAW_COLUMNS = ["Index", "D12", "E12", "b/m", "tbl", "AAA", "BAA", "lty", "ntis",
               "Rfree", "infl", "ltr", "corpr", "svar", "CRSP_SPvw"]
PREDICTORS = ["dp", "dy", "ep", "de", "tbl", "lty", "ltr", "tms", "dfy", "dfr",
              "svar", "bm", "ntis", "infl"]

# Paper, p. 1457: equity premium mean and standard deviation, percent.
PAPER_PREMIUM = {1872: (4.85, 17.79), 1927: (6.04, 19.17), 1965: (4.03, 15.70)}

# Paper, Table 1: first predictor year and in-sample adjusted R2 (percent) for
# the full sample, then the R2 for the 1927-2005 sample.
PAPER_R2 = {
    "dfy": (1919, -1.18, -1.31), "infl": (1919, -1.00, -0.99),
    "svar": (1885, -0.76, -1.32), "de": (1872, -0.75, -1.24),
    "lty": (1919, -0.63, -0.94), "tms": (1920, 0.16, 0.89),
    "tbl": (1920, 0.34, 0.15), "dfr": (1926, 0.40, 0.32),
    "dp": (1872, 0.49, 1.67), "dy": (1872, 0.91, 2.71),
    "ltr": (1926, 0.99, 0.92), "ep": (1872, 1.08, 3.20),
    "bm": (1921, 3.20, 4.14), "ntis": (1927, 8.15, 8.15),
}


def load_annual(path):
    """Read the Annual sheet and return numeric columns indexed by year."""
    raw = pd.read_excel(path, sheet_name="Annual")
    raw.columns = raw.columns.astype(str).str.strip()
    missing = [c for c in ["yyyy", *RAW_COLUMNS] if c not in raw.columns]
    if missing:
        raise ValueError(f"Annual sheet is missing columns: {missing}")

    df = raw.set_index("yyyy")[RAW_COLUMNS]
    # Newer versions of the file store some numbers as text ("1,248.29", "NaN").
    # errors="raise" so that unexpected text stops the build.
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            text = df[c].astype("string").str.replace(",", "").str.strip()
            df[c] = pd.to_numeric(text.replace({"NaN": pd.NA, "": pd.NA})).astype(float)

    df.index = df.index.astype(int)
    df = df.sort_index()
    if list(df.index) != list(range(df.index[0], df.index[-1] + 1)):
        raise ValueError("Years are duplicated or missing, so one-year lags would be wrong")
    for c in df:
        s = df[c].loc[df[c].first_valid_index():df[c].last_valid_index()]
        if s.isna().any():
            raise ValueError(f"{c} has gaps in {list(s.index[s.isna()])}")
    if (df[["Index", "D12", "E12"]] <= 0).any().any():
        raise ValueError("Index, D12 and E12 must be positive to take logs")
    return df


def build_panel(df):
    P, D, E = df["Index"], df["D12"], df["E12"]
    P_lag = P.shift(1)
    log_rf = np.log1p(df["Rfree"])
    out = pd.DataFrame(index=df.index)
    out.index.name = "year"

    # Total return = (price + 12-month dividends) / last year's price. This is
    # the version that reproduces the paper's published numbers in every period.
    out["eqprem"] = np.log((P + D) / P_lag) - log_rf
    # Same premium with the CRSP S&P 500 return (1926 on), for robustness.
    out["eqprem_crsp"] = np.log1p(df["CRSP_SPvw"]) - log_rf

    out["dp"] = np.log(D) - np.log(P)      # current price
    out["dy"] = np.log(D) - np.log(P_lag)  # lagged price
    out["ep"] = np.log(E) - np.log(P)
    out["de"] = np.log(D) - np.log(E)

    out["tbl"] = df["tbl"]
    out["lty"] = df["lty"]
    out["ltr"] = df["ltr"]
    out["tms"] = df["lty"] - df["tbl"]
    out["dfy"] = df["BAA"] - df["AAA"]
    out["dfr"] = df["corpr"] - df["ltr"]

    out["svar"] = df["svar"]
    out["bm"] = df["b/m"]
    out["ntis"] = df["ntis"]
    out["infl"] = df["infl"]
    return out


def adj_r2(panel, x, first_year, premium="eqprem"):
    """Adjusted R2 (percent) of premium[t] on x[t-1], with x from first_year."""
    pair = pd.concat([panel[premium], panel[x].loc[first_year:].shift(1)], axis=1)
    pair = pair.loc[:2005].dropna()
    n = len(pair)
    r2 = np.corrcoef(pair.T.values)[0, 1] ** 2
    return 100 * (1 - (1 - r2) * (n - 1) / (n - 2))


def compare_with_paper(panel):
    """Return one row per published number, next to the panel's own value."""
    rows = []
    for start, (mean, sd) in PAPER_PREMIUM.items():
        s = 100 * panel["eqprem"].loc[start:2005]
        rows += [(f"premium mean {start}-2005", s.mean(), mean),
                 (f"premium sd {start}-2005", s.std(), sd)]
    for x, (first, full, late) in PAPER_R2.items():
        rows += [(f"R2 {x} full sample", adj_r2(panel, x, first), full),
                 (f"R2 {x} 1927-2005", adj_r2(panel, x, 1927), late)]
    t = pd.DataFrame(rows, columns=["check", "panel", "paper"]).set_index("check")
    t["diff"] = t["panel"] - t["paper"]
    return t

def summary_plot(panel,folder):
    def summary(df):
      """
      Get summary tables for given dataframe (annual panel, both from 1871 and from 1926 onward, the latter having no missing values)
      """
        df_sum=df.describe()
        df_sum=df_sum.iloc[:,1:]
      return df_sum
    #note on the two summary tables: full data will be used for time series, partial data only used for comparison
    table_1=summary(panel)
    table_2=summary(panel[-80:-1])
    table_1.to_csv(folder/"summary_table_full.csv")
    table_2.to_csv(folder/"summary_table_partial.csv")
    #process panel safely (avoid KeyError if 'year' is already the index)
    if 'year' in panel.columns:
        panel=panel.set_index('year')
    #plot time series
    fig, axes = plt.subplots(nrows=4, ncols=4, figsize=(15, 15))
    titles=['Equity Premium',
            'Equity Premium (CRSP)',
            'Dividend-Price Ratio',
            'Dividend-Yield Ratio',
            'Earnings-Price Ratio',
            'Dividend-Earnings Ratio',
            '3-Month T-Bill Rate',
            'Long-Term Government Bond Yield',
            'Long-Term Rate on Returns',
            'Term Spread',
            'Default Yield Spread',
            'Default Return Spread',
            'Stock Variance',
            'Book-to-Market Ratio',
            'Net Equity Expansion (NYSE)',
            'CPI Inflation']
    for iter_, ax in enumerate(axes.flatten()):
        index_name = panel.columns[iter_]
        ax.plot(panel[index_name])
        ax.set_xlabel('Year', fontsize = 12)
        ax.set_ylabel(index_name, fontsize = 12)
        ax.set_title(titles[iter_], fontsize = 12)
    plt.tight_layout()
    plt.savefig(folder / "time_series.png", dpi=150)
    plt.close()
if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, target = map(Path, sys.argv[1:])
    panel = build_panel(load_annual(source))
    checks = compare_with_paper(panel)
    print(checks.round(2).to_string())
    print(f"\nLargest gap from the paper: {checks['diff'].abs().max():.3f} percentage points")
    target.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(target)
    print(f"Wrote {target}: {panel.shape[0]} years, {panel.shape[1]} columns")

summary_plot(panel,target.parent)
