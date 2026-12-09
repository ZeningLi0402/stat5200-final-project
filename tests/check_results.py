"""Independent raw-row, timing, forecast, inference and event-window checks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast import SIGNALS, read_sheet
from sources import RAW, workbooks


def check_forecasts(raw, results):
    src = read_sheet(raw / "PredictorData2025.xlsx", "Monthly").set_index("yyyymm")
    src.index = pd.to_datetime(src.index.astype(str), format="%Y%m").to_period("M")
    prices, div, earn = src.Index, src.D12, src.E12
    for horizon, freq, window, expected in (
        ("monthly", "M", 120, 240),
        ("quarterly", "Q", 40, 80),
    ):
        ledger = pd.read_csv(results / f"{horizon}_forecasts.csv")
        assert (
            len(ledger) == expected * 10
            and not ledger.duplicated(["target", "signal", "window"]).any()
        )
        history = {}
        start = "1927-01" if freq == "M" else "1927Q1"
        for target in pd.period_range(
            start, periods=(1188 if freq == "M" else 396), freq=freq
        ):
            months = pd.period_range(
                target.asfreq("M", "start"), target.asfreq("M", "end"), freq="M"
            )
            m = months[0] - 1
            returns = src.loc[months]
            y = np.prod(1 + returns.CRSP_SPvw) - np.prod(1 + returns.Rfree)
            vals = [
                np.log(div[m] / prices[m - 1]),
                np.log(earn[m] / prices[m]),
                src.tbl[m],
                src.lty[m] - src.tbl[m],
            ]
            history[target] = [y, *vals]
        data = pd.DataFrame.from_dict(history, orient="index", columns=["y", *SIGNALS])
        for (date, scheme), group in ledger.groupby(["target", "window"]):
            target = pd.Period(date, freq=freq)
            h = data.loc[: target - 1]
            if scheme == "rolling":
                h = h.tail(window)
            assert (
                group.origin.eq(str(target - 1)).all()
                and group.train_start.eq(str(h.index[0])).all()
            )
            assert group.n_train.eq(len(h)).all()
            np.testing.assert_allclose(group.actual, data.loc[target, "y"], atol=3e-15)
            for row in group.itertuples(index=False):
                forecast = h.y.mean()
                if row.signal != "mean":
                    predictor = h[row.signal]
                    # Centered covariance/variance independently verifies least squares.
                    slope = (
                        (predictor - predictor.mean())
                        @ (h.y - h.y.mean())
                        / np.sum((predictor - predictor.mean()) ** 2)
                    )
                    forecast += slope * (
                        data.loc[target, row.signal] - predictor.mean()
                    )
                    np.testing.assert_allclose(row.slope, slope, atol=4e-12)
                np.testing.assert_allclose(row.forecast, forecast, atol=4e-14)
        score = pd.read_csv(results / "forecast_scores.csv")
        for row in score.loc[score.horizon.eq(horizon)].itertuples():
            preds = ledger.loc[ledger.window.eq(row.window)].pivot(
                index="target", columns="signal", values="forecast"
            )
            y = ledger.groupby("target").actual.first()
            z = (
                (y - preds["mean"]) ** 2
                - (y - preds[row.signal]) ** 2
                + (preds[row.signal] - preds["mean"]) ** 2
            )
            t0 = ttest_1samp(z, 0).statistic
            from scipy.stats import norm

            np.testing.assert_allclose(norm.sf(t0), row.cw_p_iid, atol=4e-13)
            rmse = 100 * np.sqrt(np.mean((y - preds[row.signal]) ** 2))
            np.testing.assert_allclose(rmse, row.rmse_pp, atol=2e-14)


def check_events(results, input_path):
    events = pd.read_csv(input_path)
    assert (
        len(events) == 219
        and np.isclose(events.bls_actual_pp, events.calendar_actual_pp).all()
    )
    assert set(events.loc[events.closed == 1, "release_date"]) == {
        "2017-04-14",
        "2020-04-10",
    }
    primary = events.loc[events.closed == 0]
    models = pd.read_csv(results / "cpi_estimates.csv")
    for period, mask in [
        ("pre", primary.release_date < "2021"),
        ("post", primary.release_date >= "2021"),
    ]:
        group = primary.loc[mask]
        assert len(group) == (166 if period == "pre" else 51)
        x = group.surprise_pp / 0.1
        for metric, col in (
            ("event", "event_return_pct"),
            ("drift", "drift_return_pct"),
        ):
            y = group[col]
            beta = (x - x.mean()) @ (y - y.mean()) / ((x - x.mean()) @ (x - x.mean()))
            a = models.loc[
                (models["sample"] == "trading_day")
                & (models.outcome == metric)
                & (models.term == period)
            ].iloc[0]
            np.testing.assert_allclose(beta, a.estimate, atol=1e-12)
    assert primary.event_session.eq(primary.release_date).all()
    assert (events.previous_session < events.release_date).all() and (
        events.fifth_session > events.event_session
    ).all()
    assert set(events.loc[events.bls_url.str.endswith(".htm"), "release_date"]) == {
        "2018-11-14"
    }

    pilot = pd.read_csv(results / "cpi_pilot.csv")
    assert list(zip(pilot.release_date, pilot.reference_month)) == [
        ("2007-01-18", "2006-12"),
        ("2022-09-13", "2022-08"),
        ("2025-02-12", "2025-01"),
    ]
    pd.testing.assert_frame_equal(
        pilot,
        primary.loc[primary.release_date.isin(pilot.release_date)].reset_index(
            drop=True
        ),
    )
    assert pilot.iloc[0].bls_actual_pp == 0.5 and pilot.iloc[0].surprise_pp == 0

    summary = pd.read_csv(results / "cpi_surprise_summary.csv").set_index("period")
    for label, later in (("pre", False), ("post", True)):
        values = primary.loc[
            primary.release_date.ge("2021-01-01").eq(later), "surprise_pp"
        ]
        row = summary.loc[label]
        assert row.n == len(values) and row.n_zero == (values == 0).sum()
        np.testing.assert_allclose(
            [row.zero_share, row.sd_pp], [(values == 0).mean(), np.std(values, ddof=1)]
        )

    # Independent two-group slopes and HC3 variances, using centered scalar regressors.
    # Disjoint groups have zero cross-covariance in the fully interacted model.
    def slope_and_variance(group, outcome):
        x = group.surprise_pp.to_numpy() / 0.1
        y = group[outcome].to_numpy()
        centered = x - x.mean()
        ssx = centered @ centered
        slope = centered @ (y - y.mean()) / ssx
        residual = y - y.mean() - slope * centered
        leverage = 1 / len(x) + centered**2 / ssx
        variance = np.sum((centered * residual / (ssx * (1 - leverage))) ** 2)
        return slope, variance

    cutoffs = pd.read_csv(results / "cpi_cutoff_sensitivity.csv")
    group_counts = {
        "2021-01-01": (166, 51),
        "2021-04-01": (169, 48),
        "2021-05-01": (170, 47),
    }
    assert (
        set(zip(cutoffs.cutoff, cutoffs.outcome))
        == {(k, outcome) for k in group_counts for outcome in ("event", "drift")}
        and len(cutoffs) == 6
    )
    for row in cutoffs.itertuples():
        assert (row.n_pre, row.n_post) == group_counts[row.cutoff]
        later = primary.release_date.ge(row.cutoff)
        column = row.outcome + "_return_pct"
        b0, v0 = slope_and_variance(primary.loc[~later], column)
        b1, v1 = slope_and_variance(primary.loc[later], column)
        d, se = b1 - b0, np.sqrt(v0 + v1)
        df = len(primary) - 4
        half_width = student_t.ppf(0.975, df) * se
        np.testing.assert_allclose(
            [row.estimate, row.se_hc3, row.low, row.high, row.p_two_sided],
            [d, se, d - half_width, d + half_width, 2 * student_t.sf(abs(d / se), df)],
            atol=1e-12,
        )


def run(raw=RAW, results=ROOT / "results", input_path=ROOT / "data" / "cpi_events.csv"):
    workbooks(raw, fetch=False)
    check_forecasts(raw, results)
    check_events(results, input_path)
    print(
        "Verified 2,400 monthly and 800 quarterly entries, the CPI audit ledger and pilot, "
        "surprise summaries, and HC3 slope differences for both outcomes at all three cutoffs."
    )


if __name__ == "__main__":
    run()
