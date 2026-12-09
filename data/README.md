# Inputs and dated observations

## Welch–Goyal workbooks

The original workbook (through 2005) and 2025 workbook are the files listed alongside Welch and Goyal (2008) on [Amit Goyal's data page](https://sites.google.com/view/agoyal145).

| Local file under `data/raw/` | SHA-256 | Public input |
| --- | --- | --- |
| `PredictorData.xls` | `7917e2627d1daeb917bc3460ca9ad23be1d109c6b0e5370dbc92cecf3d16e20d` | [Original data](https://drive.google.com/file/d/1T0pCslc2vxMDt7EFGI0MJ6mndeQvObBT/view) |
| `PredictorData2025.xlsx` | `8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872` | [Updated data](https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/edit) |

`CRSP_SPvw` includes dividends. `Rfree` is the holding-period risk-free return. The index level `Index` is a price. `D12` and `E12` are trailing dividends and earnings. The valuation predictors are log ratios. Compute dividend yield with the previous month's price, earnings yield with the current price, and the term spread as `lty - tbl`. Rates and returns in these workbooks are decimals. The project creates the lagged signals before date filtering. The author uses FRED for the long-term yield from 2022. Workbook vintages are never spliced.

In the quarterly model, independently compound the three monthly market gross returns and risk-free gross returns, then subtract. Sample the same four monthly signals at the prior quarter-end. `quarterly_return_construction.csv` compares this outcome with `Quarterly.CRSP_SPvw - Quarterly.Rfree` in the updated workbook. RMSE is measured in return percentage points, while R-squared columns are percentages of benchmark squared error.

## CPI and S&P 500 event input

The frozen [calendar CSV](https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/tree/5cf3d34732b7995b3bc455139495257e64b2e1b4) provides the forecast published in the Forex Factory calendar field. The source CSV SHA-256 is `f4e92bca4168cfe6e4598d3d2a69ac933dfd6c7c94550e056498a418e3efaf5e`. The filter uses U.S. dollars and the event name `CPI m/m`. It yields exactly one record per release month from January 2007 through March 2025. This secondary archive does not authenticate the forecaster panel, a quote timestamp or a median rule. The timestamp's date component matches the BLS release dates. Some timestamps display midnight in the collector's time zone. The analysis uses the verified publication date rather than that placeholder time.

All 219 calendar actuals match the original seasonally adjusted all-items monthly figures at the published precision. The script reads each BLS press release, including early releases that lead with an unadjusted headline. The November 2018 announcement uses the official HTML because its PDF text layer is corrupted. Every row includes the source URL and SHA-256 of the official document actually parsed. See the [BLS archive](https://www.bls.gov/bls/news-release/cpi.htm).

S&P 500 daily closing index levels are from [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv). The [French daily factor file](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip) supplies an independent trading-date check. All 4,596 dates match over December 20, 2006–March 28, 2025. Future additions to these source files do not enter the event windows.

| Field | Definition |
| --- | --- |
| `release_date`, `reference_month` | BLS publication date and the month described by that release |
| `previous_session`, `event_session`, `fifth_session` | Last session before release, first session on or after release, and the fifth session after the event close |
| `closed` | 1 for April 14, 2017 and April 10, 2020, both Good Fridays. Included in sensitivity runs only. |
| `bls_actual_pp`, `calendar_actual_pp`, `forecast_pp` | First-reported CPI change, archived calendar actual and archived forecast. An entry of 0.3 means 0.3 percent monthly inflation. |
| `surprise_pp` | First-reported change minus calendar forecast. Regression slopes use this field divided by 0.1. |
| `event_return_pct`, `drift_return_pct` | Percentage price returns from previous to event close and event close to fifth close. No dividend adjustment. |
| `bls_url`, `bls_document_sha256` | Exact release used and document checksum |

To rebuild the 219-row input independently, install Poppler's `pdftotext` and run the following from the repository root. This downloads the 68 MB calendar and 219 official release documents. The default analysis uses the checked-in compact event file. The second command compares a fresh source reconstruction with that snapshot.

~~~bash
python src/fetch_cpi.py --out data/raw/cpi_rebuilt.csv
python -c "from pathlib import Path; a=Path('data/cpi_events.csv').read_bytes(); b=Path('data/raw/cpi_rebuilt.csv').read_bytes(); assert a==b, 'Inputs differ; compare source checksums and event rows'"
~~~

The earliest pilot release, January 18, 2007, describes December 2006. Its first paragraph reports an unadjusted 0.1% rise. The seasonally adjusted rise used here was 0.5%. The frozen calendar gives a 0.5% forecast and zero surprise. First Trust's same-day note quotes a consensus of 0.4%, implying a +0.1 pp surprise. The comparison documents uncertainty about the expectation proxy. The regression uses the frozen calendar consistently for all dates. [BLS original release](https://www.bls.gov/news.release/archives/cpi_01182007.pdf) · [First Trust, January 18, 2007](https://www.ftportfolios.com/Commentary/EconomicResearch/2007/1/18/Consumer_Price_Index_increases_0.5Percent_in_December)

The other pilot releases, September 13, 2022 and February 12, 2025, refer to August 2022 and January 2025. Same-day reports give the same rounded forecasts as the calendar for these two observations. All three pilot rows retain the reference month and the trading-session dates used in the return windows. [Reuters, September 13, 2022](https://www.marketscreener.com/news/latest/Monthly-U-S-consumer-prices-unexpectedly-rise-in-August-core-inflation-picks-up-41762055/) · [Reuters, February 12, 2025](https://www.reuters.com/markets/us/view-hot-jan-us-cpi-surprise-hurts-case-fed-ease-soon-2025-02-12/)
