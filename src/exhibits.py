"""Typeset regression results and plot the forecast and CPI event comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from events import OUTCOMES, PRIMARY_CUTOFF, fit_hc3, interaction_design
from scipy.stats import t as student_t

LABEL = {
    "dy": "Dividend yield",
    "ep": "Earnings yield",
    "tbl": "Treasury bill",
    "tms": "Term spread",
}
STYLE = {
    "dy": ("#227B88", "-."),
    "ep": ("#AB4C25", "-"),
    "tbl": ("#31383B", "--"),
    "tms": ("#6C5B99", ":"),
}
ROW_END = r" \\"


def write_table(path, alignment, headings, rows):
    body = [r"\begin{tabular}{" + alignment + "}", r"\toprule", *headings, r"\midrule"]
    body.extend(rows)
    body.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def lines(cells):
    return " & ".join(cells) + ROW_END


def number(value, digits=3, signed=False):
    """Format table cells and prose identically, including a plain zero at displayed precision."""
    plain = f"{value:.{digits}f}"
    if float(plain) == 0:
        return f"{0:.{digits}f}"
    return ("+" if signed and value > 0 else "") + plain


def math_cells(text, numbers):
    return lines([*text, *(f"${value}$" for value in numbers)])


def historical(out, dest):
    data = pd.read_csv(out / "replication.csv").set_index(["sample", "signal"])
    rows = []
    for s, label in LABEL.items():
        a, b = data.loc[("slide", s)], data.loc[("full", s)]
        rows.append(
            math_cells(
                [label],
                [
                    number(a.slope, 4),
                    number(a.slope_se_hc1, 4),
                    *[
                        number(v, 2, True)
                        for v in (
                            a.published_is_pct,
                            a.is_adj_pct,
                            a.published_oos_pct,
                            a.oos_adj_pct,
                            b.oos_adj_pct,
                        )
                    ],
                ],
            )
        )
    write_table(
        dest / "historical.tex",
        "lrrrrrrr",
        [
            r" & \multicolumn{2}{c}{Fitted slope} & \multicolumn{2}{c}{IS, adjusted} & \multicolumn{3}{c}{OOS, adjusted} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
            lines(
                [
                    "Predictor",
                    r"$\hat\beta$",
                    "HC1 SE",
                    "Paper",
                    "Repl.",
                    "Paper",
                    "Repl.",
                    "Full",
                ]
            ),
        ],
        rows,
    )


def forecasts(out, dest):
    data = pd.read_csv(out / "forecast_scores.csv").set_index(
        ["horizon", "signal", "window"]
    )
    rows = []
    for h in ("monthly", "quarterly"):
        if rows:
            rows.append(r"\addlinespace[3pt]")
        rows.append(
            r"\multicolumn{8}{l}{\textit{"
            + h.capitalize()
            + (" (240 forecasts)" if h == "monthly" else " (80 forecasts)")
            + "}}"
            + ROW_END
        )
        for s, label in LABEL.items():
            a, b = data.loc[(h, s, "expanding")], data.loc[(h, s, "rolling")]
            rows.append(
                math_cells(
                    [label],
                    [
                        number(a.rmse_pp),
                        number(a.r2_common_pct, 2, True),
                        number(a.cw_p),
                        number(b.rmse_pp),
                        number(b.r2_common_pct, 2, True),
                        number(b.r2_matched_pct, 2, True),
                        number(b.cw_p),
                    ],
                )
            )
    write_table(
        dest / "forecasts.tex",
        "lrrrrrrr",
        [
            r" & \multicolumn{3}{c}{Expanding estimation} & \multicolumn{4}{c}{Ten-year rolling estimation} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
            lines(
                [
                    "Predictor",
                    "RMSE",
                    r"$R^2_E$",
                    r"$p_{CW}$",
                    "RMSE",
                    r"$R^2_E$",
                    r"$R^2_R$",
                    r"$p_{CW}$",
                ]
            ),
        ],
        rows,
    )


def make_event_tables(out, dest):
    d = pd.read_csv(out / "cpi_estimates.csv").set_index(["sample", "outcome", "term"])
    rows = []
    for term, text in (
        ("pooled", "All trading-day releases"),
        ("pre", "2007--2020"),
        ("post", "2021--March 2025"),
        ("post_minus_pre", "Later minus earlier"),
    ):
        cells = []
        for outcome in ("event", "drift"):
            a = d.loc[("trading_day", outcome, term)]
            cells += [
                number(a.estimate, signed=True),
                f"[{number(a.low, signed=True)},\\,{number(a.high, signed=True)}]",
                number(a.p_two_sided),
            ]
        rows.append(math_cells([text], cells))
    write_table(
        dest / "cpi.tex",
        "lrr rrrr",
        [
            r" & \multicolumn{3}{c}{Previous close to release close} & \multicolumn{3}{c}{Release close to fifth close} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            lines(["Sample", "Slope", r"95\% CI", r"$p$", "Slope", r"95\% CI", r"$p$"]),
        ],
        rows,
    )
    pilot = pd.read_csv(out / "cpi_pilot.csv")
    rows = []
    for _, a in pilot.iterrows():
        rows.append(
            math_cells(
                [
                    a.reference_month,
                    a.release_date,
                    a.previous_session,
                    a.fifth_session,
                ],
                [
                    number(a.bls_actual_pp, 1, True),
                    number(a.forecast_pp, 1, True),
                    number(a.surprise_pp, 1, True),
                    number(a.event_return_pct, 2, True),
                    number(a.drift_return_pct, 2, True),
                ],
            )
        )
    write_table(
        dest / "pilot.tex",
        "llllrrrrr",
        [
            lines(
                [
                    "Ref. month",
                    "Release",
                    "Prior close",
                    "Fifth close",
                    "Print",
                    "Exp.",
                    "News",
                    "Day",
                    "Drift",
                ]
            )
        ],
        rows,
    )


def continuity(out, dest):
    cont = pd.read_csv(out / "continuity_1947_2025.csv").set_index(
        ["horizon", "signal", "window"]
    )
    alt = pd.read_csv(out / "quarterly_sheet_scores.csv").set_index(
        ["signal", "window"]
    )
    rows = []
    for s, label in LABEL.items():
        values = [
            cont.loc[(h, s, w), "r2_common_pct"]
            for h in ("monthly", "quarterly")
            for w in ("expanding", "rolling")
        ]
        values += [alt.loc[(s, w), "r2_common_pct"] for w in ("expanding", "rolling")]
        rows.append(math_cells([label], [number(v, 2, True) for v in values]))
    write_table(
        dest / "robustness.tex",
        "lrrrrrr",
        [
            r" & \multicolumn{4}{c}{1947--2025, full evaluation history} & \multicolumn{2}{c}{2006--2025} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
            r" & \multicolumn{2}{c}{Monthly} & \multicolumn{2}{c}{Quarterly} & \multicolumn{2}{c}{Quarterly sheet} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            lines(["Predictor", "Exp.", "Roll.", "Exp.", "Roll.", "Exp.", "Roll."]),
        ],
        rows,
    )


def prose_macros(out, dest):
    cpi = pd.read_csv(out / "cpi_estimates.csv").set_index(
        ["sample", "outcome", "term"]
    )
    main = cpi.loc["trading_day"]
    drift = main.loc[("drift", "post")]
    change = main.loc[("event", "post_minus_pre")]
    closed = cpi.loc["include_closures"]
    cutoffs = pd.read_csv(out / "cpi_cutoff_sensitivity.csv").set_index(
        ["cutoff", "outcome"]
    )
    influence = (
        pd.read_csv(out / "cpi_influence.csv")
        .query("outcome == 'event'")
        .set_index("omitted")
    )
    omit = influence.loc["2022-09-13"]
    survey = pd.read_csv(out / "cpi_surprise_summary.csv").set_index("period")
    long_eval = (
        pd.read_csv(out / "continuity_1947_2025.csv")
        .query("signal == 'dy' and window == 'expanding'")
        .set_index("horizon")
    )
    macros = {
        "EventPostSlope": number(main.loc[("event", "post"), "estimate"]),
        "EventChange": number(change.estimate),
        "EventChangeP": number(change.p_two_sided),
        "EventHolmP": number(change.interaction_p_holm2),
        "DriftPostSlope": number(drift.estimate),
        "DriftLow": number(drift.low, signed=True),
        "DriftHigh": number(drift.high, signed=True),
        "ClosedEvent": number(closed.loc[("event", "post_minus_pre"), "estimate"]),
        "ClosedDrift": number(closed.loc[("drift", "post_minus_pre"), "estimate"]),
        "LeaveMin": number(influence.interaction.min()),
        "LeaveMax": number(influence.interaction.max()),
        "OmitSept": number(omit.interaction),
        "OmitSeptP": number(omit.p_two_sided),
    }
    for month, cutoff in (("April", "2021-04-01"), ("May", "2021-05-01")):
        event = cutoffs.loc[(cutoff, "event")]
        macros[month + "Change"] = number(event.estimate)
        macros[month + "ChangeP"] = number(event.p_two_sided)
    for period in ("pre", "post"):
        group = survey.loc[period]
        macros[period.title() + "ZeroShare"] = number(100 * group.zero_share, 1)
        macros[period.title() + "SurpriseSD"] = number(group.sd_pp)
    for horizon in ("monthly", "quarterly"):
        model = long_eval.loc[horizon]
        macros[horizon.title() + "LongDyR"] = number(model.r2_common_pct, 2, True)
        macros[horizon.title() + "LongDyP"] = number(model.cw_p)
    (dest / "macros.tex").write_text(
        "".join(
            r"\newcommand{" + "\\" + name + "}{" + value + "}\n"
            for name, value in macros.items()
        ),
        encoding="utf-8",
    )


def loss_figure(out, dest):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.55), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.13, right=0.98, top=0.91, bottom=0.19, hspace=0.24, wspace=0.10
    )
    for row, (horizon, freq) in enumerate((("monthly", "M"), ("quarterly", "Q"))):
        ledger = pd.read_csv(out / f"{horizon}_forecasts.csv")
        loss = ledger.pivot(
            index="target", columns=["window", "signal"], values="error"
        ).pow(2)
        benchmark = loss[("expanding", "mean")]
        dates = pd.PeriodIndex(loss.index, freq=freq).to_timestamp(how="end")
        start = pd.Timestamp("2005-12-31")
        for col, window in enumerate(("expanding", "rolling")):
            ax = axes[row, col]
            ax.axhline(0, color="#66747A", lw=0.8)
            for signal, (color, style) in STYLE.items():
                gain = (benchmark - loss[(window, signal)]).cumsum() * 10000
                ax.plot(
                    [start, *dates],
                    [0, *gain],
                    label=LABEL[signal],
                    color=color,
                    ls=style,
                    lw=1.55,
                )
            ax.set_xlim(start, pd.Timestamp("2026-01-01"))
            ax.xaxis.set_major_locator(mdates.YearLocator(5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.grid(axis="y", alpha=0.2, lw=0.5)
            if col == 0:
                ax.set_ylabel(horizon.capitalize() + "\ngain (pp²)")
    for ax, title in zip(axes[0], ("Expanding window", "Ten-year rolling window")):
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.savefig(
        dest / "cumulative_loss.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def conditional_mean_band(fit, design):
    beta, covariance, df = fit
    mean = design @ beta
    se = np.sqrt(np.sum((design @ covariance) * design, axis=1))
    half_width = student_t.ppf(0.975, df) * se
    return mean, mean - half_width, mean + half_width


def cpi_figure(primary, dest):
    post = primary.release_date.ge(PRIMARY_CUTOFF)
    x = interaction_design(primary.surprise_pp, post)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.3, wspace=0.22)
    for ax, (outcome, column), title in zip(
        axes, OUTCOMES.items(), ("Announcement day", "Next five trading sessions")
    ):
        fit = fit_hc3(x, primary[column])
        ax.axhline(0, color="#707B80", lw=0.7)
        for later, color, marker, ls, label in (
            (False, "#206A79", "o", "--", "2007–2020"),
            (True, "#A34823", "^", "-", "2021–March 2025"),
        ):
            group = primary.loc[post.eq(later)]
            ax.scatter(
                group.surprise_pp,
                group[column],
                color=color,
                marker=marker,
                s=15 if later else 12,
                alpha=0.54 if later else 0.36,
                linewidths=0,
                zorder=2,
            )
            grid = np.linspace(group.surprise_pp.min(), group.surprise_pp.max(), 151)
            mean, low, high = conditional_mean_band(
                fit, interaction_design(grid, later)
            )
            ax.fill_between(grid, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(grid, mean, color=color, ls=ls, lw=1.8, label=label, zorder=3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("CPI surprise (percentage points)")
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
        ax.grid(axis="y", alpha=0.2, lw=0.5)
        if outcome == "event":
            sept = primary.loc[primary.release_date.eq("2022-09-13")].iloc[0]
            ax.annotate(
                "Sep 2022",
                xy=(sept.surprise_pp, sept[column]),
                xytext=(16, -9),
                textcoords="offset points",
                fontsize=7,
                color="#733116",
                arrowprops={"arrowstyle": "-", "color": "#733116", "lw": 0.6},
            )
    axes[0].set_ylabel("S&P 500 price return (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.savefig(
        dest / "cpi_response.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def run(out: Path, dest: Path, primary):
    dest.mkdir(parents=True, exist_ok=True)
    historical(out, dest)
    forecasts(out, dest)
    make_event_tables(out, dest)
    continuity(out, dest)
    prose_macros(out, dest)
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        loss_figure(out, dest)
        cpi_figure(primary, dest)
