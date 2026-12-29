# welch_goyal
Replicating Welch and Goyal's 2008 paper "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction", testing well-known stock-return predictors against the historical equity premium mean


## Build the annual panel

1. Download "Original data (up to 2005)" from [Amit Goyal's site](https://sites.google.com/view/agoyal145) and save it as `data/PredictorData.xls`. The `data/` folder is not committed, because the file contains CRSP and Ibbotson series.
2. Run:

```
pip install -r requirements.txt
python build_data.py data/PredictorData.xls data/annual_panel.csv
```

The script prints each result next to the paper's published number, then writes one row per year.

| Column | Definition | First year |
|---|---|---|
| `eqprem` | log((Index + D12) / last year's Index) − log(1 + Rfree) | 1872 |
| `eqprem_crsp` | log(1 + CRSP S&P 500 return) − log(1 + Rfree) | 1926 |
| `dp` | log(D12) − log(Index) | 1871 |
| `dy` | log(D12) − log(last year's Index) | 1872 |
| `ep` | log(E12) − log(Index) | 1871 |
| `de` | log(D12) − log(E12) | 1871 |
| `tbl` | Treasury-bill rate | 1920 |
| `lty` | long-term government bond yield | 1919 |
| `ltr` | long-term government bond return | 1926 |
| `tms` | lty − tbl | 1920 |
| `dfy` | BAA yield − AAA yield | 1919 |
| `dfr` | corporate bond return − ltr | 1926 |
| `svar` | sum of squared daily S&P 500 returns (1885 covers February to December) | 1885 |
| `bm` | book-to-market, Dow Jones Industrial Average | 1921 |
| `ntis` | net equity expansion, NYSE | 1926 |
| `infl` | CPI inflation | 1913 |

- **Units:** decimals, so 0.05 means 5%. `eqprem`, `dp`, `dy`, `ep` and `de` are in logs.
- **Timing:** every column is dated to its own year. Lag the predictors by one year before regressing.
- **Matching Table 1:** start `infl` in 1919 and `ntis` in 1927. The panel keeps their earlier years.
- **Equity premium:** `eqprem` is the version that reproduces the paper's numbers. `eqprem_crsp` is for robustness.
