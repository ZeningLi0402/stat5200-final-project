"""Produce booktabs fragments and the vector figure from the full-precision CSV results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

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


def r2(x):
    return f"{x:+.2f}"


def signed(x):
    return f"{x:+.3f}"


def historical(out, dest):
    data = pd.read_csv(out / "replication.csv").set_index(["sample", "signal"])
    rows = []
    for s, label in LABEL.items():
        a, b = data.loc[("slide", s)], data.loc[("full", s)]
        rows.append(
            lines(
                [
                    label,
                    f"{a.slope:.4f}",
                    f"{a.slope_se_hc1:.4f}",
                    r2(a.published_is_pct),
                    r2(a.is_adj_pct),
                    r2(a.published_oos_pct),
                    r2(a.oos_adj_pct),
                    r2(b.oos_adj_pct),
                ]
            )
        )
    write_table(
        dest / "historical.tex",
        "lrrrrrrr",
        [
            r" & \multicolumn{2}{c}{Fitted slope} & \multicolumn{2}{c}{IS, adjusted} & \multicolumn{3}{c}{OOS, adjusted} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
            lines(
                ["Predictor", r"$\hat\beta$", "HC1 SE", "Paper", "Repl.", "Paper", "Repl.", "Full"]
            ),
        ],
        rows,
    )


def forecasts(out, dest):
    data = pd.read_csv(out / "forecast_scores.csv").set_index(["horizon", "signal", "window"])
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
                lines(
                    [
                        label,
                        f"{a.rmse_pp:.3f}",
                        r2(a.r2_common_pct),
                        f"{a.cw_p:.3f}",
                        f"{b.rmse_pp:.3f}",
                        r2(b.r2_common_pct),
                        r2(b.r2_matched_pct),
                        f"{b.cw_p:.3f}",
                    ]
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
        cells = [text]
        for outcome in ("event", "drift"):
            a = d.loc[("trading_day", outcome, term)]
            cells += [
                signed(a.estimate),
                f"[{signed(a.low)}, {signed(a.high)}]",
                f"{a.p_two_sided:.3f}",
            ]
        rows.append(lines(cells))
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
        f = lambda y: f"{y:+.1f}"
        rows.append(
            lines(
                [
                    a.release_date,
                    a.previous_session,
                    a.fifth_session,
                    f(a.bls_actual_pp),
                    f(a.forecast_pp),
                    f(a.surprise_pp),
                    f"{a.event_return_pct:+.2f}",
                    f"{a.drift_return_pct:+.2f}",
                ]
            )
        )
    write_table(
        dest / "pilot.tex",
        "lllrrrrr",
        [
            lines(
                [
                    "Release",
                    "Prior session",
                    "Fifth session",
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
    cont = pd.read_csv(out / "continuity_1947_2025.csv").set_index(["horizon", "signal", "window"])
    alt = pd.read_csv(out / "quarterly_sheet_scores.csv").set_index(["signal", "window"])
    rows = []
    for s, label in LABEL.items():
        values = [
            cont.loc[(h, s, w), "r2_common_pct"]
            for h in ("monthly", "quarterly")
            for w in ("expanding", "rolling")
        ]
        values += [alt.loc[(s, w), "r2_common_pct"] for w in ("expanding", "rolling")]
        rows.append(lines([label, *[r2(x) for x in values]]))
    write_table(
        dest / "robustness.tex",
        "lrrrrrr",
        [
            r" & \multicolumn{4}{c}{1947--2025, full evaluation history} & \multicolumn{2}{c}{2006--2025} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
            r" & \multicolumn{2}{c}{Monthly} & \multicolumn{2}{c}{Quarterly} & \multicolumn{2}{c}{Quarterly sheet} \\",
            lines(["Predictor", "Exp.", "Roll.", "Exp.", "Roll.", "Exp.", "Roll."]),
        ],
        rows,
    )


def loss_figure(out, dest):
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharex=True, layout="constrained")
        for ax, h, freq in zip(axes, ("monthly", "quarterly"), ("M", "Q")):
            ledger = pd.read_csv(out / f"{h}_forecasts.csv")
            errors = ledger.loc[ledger.window.eq("expanding")].pivot(
                index="target", columns="signal", values="error"
            )
            loss = errors.pow(2)
            dates = pd.PeriodIndex(loss.index, freq=freq).to_timestamp(how="end")
            ax.axhline(0, color="#9BA4A7", lw=0.8)
            for s, (color, style) in STYLE.items():
                gain = (loss["mean"] - loss[s]).cumsum() * 10000
                ax.plot(
                    [pd.Timestamp("2005-12-31"), *dates],
                    [0, *gain],
                    label=LABEL[s],
                    color=color,
                    ls=style,
                    lw=1.65,
                )
            ax.set_title(h.capitalize(), loc="left", fontsize=11, fontweight="bold")
            ax.set_xlim(pd.Timestamp("2005-12-31"), pd.Timestamp("2025-12-31"))
            ax.xaxis.set_major_locator(mdates.YearLocator(5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.tick_params(length=2.5)
            ax.grid(axis="y", alpha=0.2, lw=0.5)
        axes[0].set_ylabel("Cumulative gain (pp squared)")
        axes[0].legend(frameon=False, ncol=2, loc="lower left", fontsize=7)
        fig.savefig(dest / "cumulative_loss.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def run(out: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    historical(out, dest)
    forecasts(out, dest)
    make_event_tables(out, dest)
    continuity(out, dest)
    loss_figure(out, dest)
