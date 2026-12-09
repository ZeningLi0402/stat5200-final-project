# Forecasting the U.S. equity premium

STAT 5200, Fall 2026. Zening Li.

The report evaluates four unrestricted one-predictor regressions at monthly and quarterly horizons, then measures the S&P 500 response to CPI surprises on the announcement day and over the next five trading sessions.

[Read the report](report/paper.pdf) · [LaTeX source](report/paper.tex) · [Input sources and data dictionary](data/README.md)

## Reproduce the paper

Use Python 3.12 and Tectonic (or a complete TeX Live distribution with pdfLaTeX). From the repository root, run the following on macOS or Linux.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --fetch --check --pdf
~~~

The command verifies both Excel vintages, rebuilds the CSV ledgers, generates the tables, prose statistics and two vector figures, checks forecasts and event estimates, and compiles the PDF. A Git checkout downloads missing workbooks from Amit Goyal's public links. If those links change, place the two files listed in the data notes in `data/raw/`. The accompanying offline course ZIP already includes them. Omit `--pdf` for a Python-only run. With a populated input cache, the analysis requires no network. The first run of Tectonic can require a network connection for its format and fonts.

The CPI analysis uses a small, frozen, source-linked event ledger. An optional rebuild from the full original calendar CSV, BLS releases and daily closes is documented in [the data notes](data/README.md). The report can also be typeset from the checked-in generated exhibits by running `tectonic paper.tex` inside `report/`.

## What each part reproduces

| Component | File or command | Expected output |
| --- | --- | --- |
| Table 3 replication and endpoint check | `src/forecast.py` | 925 historical months and 685 forecasts under the original Table 3 dates, plus the 948-month sensitivity |
| Monthly extension | `results/monthly_forecasts.csv` | 240 dates × two windows × four models and a mean, 2,400 rows |
| Quarterly extension | `results/quarterly_forecasts.csv` | 80 dates × two windows × four models and a mean, 800 rows |
| Forecast comparisons | `results/forecast_scores.csv` | RMSE, two OOS benchmarks, matched Clark–West tests, direct paired-loss tests and Holm corrections |
| Sensitivity runs | `results/continuity_1947_2025.csv`, `results/quarterly_sheet_scores.csv` | Longer evaluation history and the separately published quarterly return construction |
| CPI response and drift | `src/events.py`, `results/cpi_estimates.csv` | Pooled slopes, separate period slopes, intercepts, and the post-minus-pre slope contrast |
| CPI sensitivity | `results/cpi_cutoff_sensitivity.csv`, `results/cpi_influence.csv` | January, April and May 2021 release-date splits for both outcomes, plus 217 single-release omissions per outcome |
| CPI forecast proxy | `results/cpi_surprise_summary.csv` | Counts, zero-surprise shares and sample standard deviations on each side of January 2021 |
| Event provenance | `data/cpi_events.csv`, `results/cpi_pilot.csv` | 219 dated BLS releases, forecast values, event and fifth-session returns, and three audit examples |
| Code and numeric checks | `tests/check_results.py` | Source integrity, all 3,200 ledger entries, quarter alignment, independent return calculations and event slopes |
| Report exhibits | `src/exhibits.py`, `report/generated/` | Five tables, shared prose macros, a four-panel cumulative-loss figure and CPI scatterplots with pointwise HC3 mean bands |

## The uploaded monthly notebook

`notebooks/monthly_extension.ipynb` is the supplied executed notebook. Its regressions already include the term spread. Its expanding and matched rolling means, lags, dates, raw OOS values, and 2,160 logged forecasts were checked. Its direct loss test compares rolling and expanding models. Its Clark–West tests compare each predictor with its same-window mean. The report adds HAC inference and keeps the notebook's zero-lag results in the CSV for reconciliation. A negative raw OOS score describes realized errors. This design cannot attribute the entire loss to estimation variance.

To re-run the notebook audit after rebuilding the project, install its display and table-export dependencies and execute the audit command.

~~~bash
python -m pip install -r requirements-notebook.txt
python tests/check_notebook.py
~~~

The audit executes all eight code cells in a temporary directory and checks the exported tables and figure. To run interactively, place the updated workbook beside the notebook or set its `DATA_PATH` to the workbook under `data/raw/`.

## Statistical conventions

The primary extension uses four predictors and a shared 2006–2025 target window. Forecasts use only completed outcomes. The historical replication uses adjusted OOS R-squared. Extension scores use raw R-squared. All Clark–West tests are one-sided with matched windows. The HAC variance uses Bartlett weights and a finite-sample factor of n/(n−1). The baseline bandwidth is 4 monthly and 3 quarterly for the 20-year evaluation. The CPI model uses HC3 intervals, separate intercepts on each side of January 2021, and a surprise unit of 0.1 CPI percentage point. The calendar cut is a descriptive period comparison.

Figure 1 uses the expanding mean for both estimation windows, so the plotted gains are directly comparable within a horizon. Table 2 also reports the matched rolling-mean comparison. Figure 2 uses the pooled interaction's HC3 covariance and residual degrees of freedom for both period-specific mean bands. The CPI outcome family contains the two primary January-cutoff interaction tests. Alternative cutoffs and single-event omissions are reported with raw two-sided p-values. The January 2007 forecast-source disagreement is documented in the data notes.

The downloadable project ZIP includes the local Git history and the project remote. After unzipping, an authenticated repository owner can publish from the project directory with `git push origin main`. The workbook binaries are included in the offline ZIP and excluded from Git.

[Project repository](https://github.com/ZeningLi0402/stat5200-final-project)
