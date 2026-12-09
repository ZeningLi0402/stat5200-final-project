"""Recursive, one-period-ahead forecasts for monthly and nonoverlapping quarterly returns."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SIGNALS = ("dy", "ep", "tbl", "tms")
TABLE3 = {"dy": (0.47, -1.12), "ep": (0.54, -1.04), "tbl": (0.20, -0.08), "tms": (0.18, 0.22)}


def read_sheet(path, sheet):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Cannot parse header or footer", category=UserWarning
        )
        return pd.read_excel(path, sheet_name=sheet)


def build_panels(path):
    frame = read_sheet(path, "Monthly")
    frame.index = pd.PeriodIndex(
        pd.to_datetime(frame.pop("yyyymm").astype(str), format="%Y%m"), freq="M"
    )
    frame = frame.sort_index()
    assert frame.index.equals(pd.period_range(frame.index.min(), frame.index.max(), freq="M"))
    assert (frame[["D12", "E12", "Index"]].dropna() > 0).all().all()
    signal = pd.DataFrame(index=frame.index)
    signal["dy"] = np.log(frame.D12) - np.log(frame.Index.shift(1))
    signal["ep"] = np.log(frame.E12) - np.log(frame.Index)
    signal["tbl"] = frame.tbl
    signal["tms"] = frame.lty - frame.tbl
    market_rf = frame[["CRSP_SPvw", "Rfree"]]
    monthly = signal.shift(1).assign(y=frame.CRSP_SPvw - frame.Rfree).loc["1927":]
    quarter_ids = frame.index.asfreq("Q")
    endpoints = signal.iloc[frame.index.month % 3 == 0].copy()
    endpoints.index = endpoints.index.asfreq("Q")
    gross = (1 + market_rf).groupby(quarter_ids).prod(min_count=3)
    quarterly = endpoints.shift(1).assign(y=gross.CRSP_SPvw - gross.Rfree).loc["1927":]
    for panel in (monthly, quarterly):
        assert np.isfinite(panel.to_numpy()).all()
    return monthly, quarterly


def fitted(x, y):
    """OLS intercept and slopes, solved jointly for one regression."""
    design = np.column_stack((np.ones(len(y)), x))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Singular design in prediction regression")
    return beta, design


def walk(panel, start, rolling):
    """Keep forecast origins and completed training observations explicit in the ledger."""
    first = panel.index.get_loc(start)
    if first < rolling:
        raise ValueError("Insufficient pre-evaluation history")
    rows = []
    for i in range(first, len(panel)):
        target = panel.index[i]
        lagged_signals = panel.iloc[i]
        for window, left in (("expanding", 0), ("rolling", i - rolling)):
            history = panel.iloc[left:i]
            y = history.y.to_numpy()
            common = (
                str(target),
                str(target - 1),
                str(history.index[0]),
                len(history),
                window,
                lagged_signals.y,
            )
            rows.append((*common, "mean", y.mean(), 0.0, y.mean()))
            for name in SIGNALS:
                beta, _ = fitted(history[name].to_numpy(), y)
                rows.append((*common, name, *beta, beta[0] + beta[1] * lagged_signals[name]))
    return pd.DataFrame(
        rows,
        columns=[
            "target",
            "origin",
            "train_start",
            "n_train",
            "window",
            "actual",
            "signal",
            "intercept",
            "slope",
            "forecast",
        ],
    ).assign(error=lambda d: d.actual - d.forecast)


def mean_test(values, lags, one_sided=True):
    """Bartlett HAC mean test. Lags=0 reproduces the sample-standard-error test."""
    values = np.asarray(values)
    n = len(values)
    centered = values - values.mean()
    long_run = centered @ centered
    for k in range(1, lags + 1):
        long_run += 2 * (1 - k / (lags + 1)) * (centered[k:] @ centered[:-k])
    stat = values.mean() / np.sqrt(long_run / (n * (n - 1)))
    p = norm.sf(stat) if one_sided else 2 * norm.sf(abs(stat))
    return stat, p


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def score_ledger(ledger):
    forecasts = ledger.pivot(index="target", columns=["window", "signal"], values="forecast")
    y = ledger.groupby("target").actual.first()
    loss = forecasts.sub(y, axis=0).pow(2)
    n = len(y)
    lags = int(4 * (n / 100) ** (2 / 9))
    exp_mean = loss[("expanding", "mean")].mean()
    rows = []
    for window in ("expanding", "rolling"):
        mean_loss = loss[(window, "mean")]
        for name in SIGNALS:
            model_loss = loss[(window, name)]
            cw = (
                mean_loss
                - model_loss
                + (forecasts[(window, "mean")] - forecasts[(window, name)]) ** 2
            )
            t_hac, p_hac = mean_test(cw, lags)
            d = loss[("rolling", name)] - loss[("expanding", name)]
            rows.append(
                {
                    "signal": name,
                    "window": window,
                    "n": n,
                    "hac_lags": lags,
                    "rmse_pp": 100 * np.sqrt(model_loss.mean()),
                    "common_mean_rmse_pp": 100 * np.sqrt(exp_mean),
                    "matched_mean_rmse_pp": 100 * np.sqrt(mean_loss.mean()),
                    "r2_common_pct": 100 * (1 - model_loss.mean() / exp_mean),
                    "r2_matched_pct": 100 * (1 - model_loss.mean() / mean_loss.mean()),
                    "cw_t": t_hac,
                    "cw_p": p_hac,
                    "cw_p_iid": mean_test(cw, 0)[1],
                    "window_loss_p": mean_test(d, lags, one_sided=False)[1],
                    "window_loss_p_iid": mean_test(d, 0, one_sided=False)[1],
                }
            )
    return pd.DataFrame(rows)


def replication(panel):
    rows = []
    for label, first, last in (("slide", "1927-12", "2004-12"), ("full", "1927-01", "2005-12")):
        sample = panel.loc[first:last]
        n = len(sample)
        ledger = walk(sample, sample.index[240], 120)
        ledger = ledger.loc[ledger.window.eq("expanding")]
        ledger = ledger.pivot(index="target", columns="signal", values="error")
        t = len(ledger)
        for name in SIGNALS:
            y = sample.y.to_numpy()
            beta, X = fitted(sample[name], y)
            residual = y - X @ beta
            inv = np.linalg.inv(X.T @ X)
            xu = X * residual[:, None]
            cov = n / (n - 2) * inv @ (xu.T @ xu) @ inv
            raw_is = 1 - residual @ residual / np.sum((y - y.mean()) ** 2)
            raw_os = 1 - ledger[name].pow(2).sum() / ledger["mean"].pow(2).sum()
            rows.append(
                {
                    "sample": label,
                    "signal": name,
                    "n": n,
                    "first_oos": ledger.index[0],
                    "n_oos": t,
                    "intercept": beta[0],
                    "slope": beta[1],
                    "slope_se_hc1": np.sqrt(cov[1, 1]),
                    "is_adj_pct": 100 * (1 - (1 - raw_is) * (n - 1) / (n - 2)),
                    "oos_adj_pct": 100 * (1 - (1 - raw_os) * (t - 1) / (t - 2)),
                    "published_is_pct": TABLE3[name][0],
                    "published_oos_pct": TABLE3[name][1],
                }
            )
    return pd.DataFrame(rows)


def run(raw: Path, out: Path):
    old, _ = build_panels(raw / "PredictorData.xls")
    month, quarter = build_panels(raw / "PredictorData2025.xlsx")
    quarterly_sheet_check(raw / "PredictorData2025.xlsx", quarter, out)
    replication(old).to_csv(out / "replication.csv", index=False)
    stats, scores, continuity = [], [], []
    for label, panel, first, earlier, roll in (
        ("monthly", month, "2006-01", "1947-01", 120),
        ("quarterly", quarter, "2006Q1", "1947Q1", 40),
    ):
        all_forecasts = walk(panel, earlier, roll)
        extension = all_forecasts.loc[all_forecasts.target >= first]
        extension.to_csv(out / f"{label}_forecasts.csv", index=False)
        scores.append(score_ledger(extension).assign(horizon=label))
        continuity.append(score_ledger(all_forecasts).assign(horizon=label))
        for part, sample in (
            ("training", panel.loc[panel.index < pd.Period(first, freq=panel.index.freq)]),
            ("evaluation", panel.loc[first:]),
        ):
            stats.append(
                {
                    "horizon": label,
                    "period": part,
                    "n": len(sample),
                    "first": str(sample.index[0]),
                    "last": str(sample.index[-1]),
                    "mean_pp": 100 * sample.y.mean(),
                    "sd_pp": 100 * sample.y.std(),
                }
            )
    score = pd.concat(scores, ignore_index=True)
    score["cw_p_holm16"] = holm(score.cw_p)
    score.to_csv(out / "forecast_scores.csv", index=False)
    pd.concat(continuity, ignore_index=True).to_csv(out / "continuity_1947_2025.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "sample.csv", index=False)
    pd.DataFrame(
        {
            "vintage": ["2005", "2025"],
            "n": [len(old)] * 2,
            "mean_pp": [100 * old.y.mean(), 100 * month.loc[old.index].y.mean()],
        }
    ).to_csv(out / "overlap_vintages.csv", index=False)


def quarterly_sheet_check(path, panel, out):
    """Repeat the horizon test with the publisher's separate quarterly return and bill series."""
    sheet = read_sheet(path, "Quarterly")
    codes = sheet.yyyyq.astype(str)
    sheet.index = pd.PeriodIndex(codes.str[:-1] + "Q" + codes.str[-1], freq="Q")
    alternate = panel.assign(y=(sheet.CRSP_SPvw - sheet.Rfree).loc[panel.index])
    assert np.isfinite(alternate.to_numpy()).all()
    comparison = pd.DataFrame({"compounded": panel.y, "quarterly_sheet": alternate.y})
    comparison.index.name = "quarter"
    comparison.to_csv(out / "quarterly_return_construction.csv")
    score_ledger(walk(alternate, "2006Q1", 40)).to_csv(
        out / "quarterly_sheet_scores.csv", index=False
    )
