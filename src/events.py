"""CPI release-day response and post-close drift, in S&P 500 price-return percentage points."""

import numpy as np
import pandas as pd
from forecast import holm
from scipy.stats import t as student_t

OUTCOMES = {"event": "event_return_pct", "drift": "drift_return_pct"}


def fit_hc3(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("Singular event-study design")
    bread = np.linalg.inv(x.T @ x)
    leverage = np.sum((x @ bread) * x, axis=1)
    scaled = x * ((y - x @ beta) / (1 - leverage))[:, None]
    return beta, bread @ (scaled.T @ scaled) @ bread, len(y) - rank


def inference(fit, weights):
    beta, covariance, df = fit
    c = np.array(weights)
    slope = c @ beta
    se = np.sqrt(c @ covariance @ c)
    width = student_t.ppf(0.975, df) * se
    return {
        "estimate": slope,
        "se_hc3": se,
        "low": slope - width,
        "high": slope + width,
        "p_two_sided": 2 * student_t.sf(abs(slope / se), df),
    }


def regressions(events, sample):
    x = events.surprise_pp.to_numpy() / 0.1
    post = (events.release_date >= "2021-01-01").astype(float).to_numpy()
    full = np.column_stack((np.ones(len(x)), x, post, x * post))
    rows = []
    for name, column in OUTCOMES.items():
        pooled = fit_hc3(full[:, :2], events[column])
        model = fit_hc3(full, events[column])
        for term, fit, contrast in (
            ("pooled", pooled, [0, 1]),
            ("pre", model, [0, 1, 0, 0]),
            ("post", model, [0, 1, 0, 1]),
            ("post_minus_pre", model, [0, 0, 0, 1]),
            ("pre_intercept", model, [1, 0, 0, 0]),
            ("post_intercept", model, [1, 0, 1, 0]),
        ):
            rows.append(
                dict(
                    sample=sample,
                    outcome=name,
                    term=term,
                    n=len(x),
                    n_pre=int((1 - post).sum()),
                    n_post=int(post.sum()),
                    **inference(fit, contrast),
                )
            )
    return pd.DataFrame(rows)


def run(input_path, out):
    all_events = pd.read_csv(input_path)
    primary = all_events.loc[all_events.closed.eq(0)]
    assert primary.release_date.equals(primary.event_session.rename("release_date"))
    assert np.allclose(all_events.surprise_pp, all_events.bls_actual_pp - all_events.forecast_pp)
    samples = [regressions(primary, "trading_day"), regressions(all_events, "include_closures")]
    score = pd.concat(samples, ignore_index=True)
    score["interaction_p_holm2"] = np.nan
    for sample in score["sample"].unique():
        select = score["sample"].eq(sample) & score.term.eq("post_minus_pre")
        score.loc[select, "interaction_p_holm2"] = holm(score.loc[select, "p_two_sided"])
    score.to_csv(out / "cpi_estimates.csv", index=False)
    # Leave each event out to show how much one announcement can move the interaction.
    sensitivity = []
    for i, row in primary.iterrows():
        reduced = regressions(primary.drop(i), "leave_one_out")
        terms = reduced.loc[reduced.term.eq("post_minus_pre")]
        for _, term in terms.iterrows():
            sensitivity.append(
                {"omitted": row.release_date, "outcome": term.outcome, "interaction": term.estimate}
            )
    pd.DataFrame(sensitivity).to_csv(out / "cpi_influence.csv", index=False)
    primary.loc[primary.release_date.isin(["2019-06-12", "2022-09-13", "2025-02-12"])].to_csv(
        out / "cpi_pilot.csv", index=False
    )
