"""Re-execute the supplied monthly notebook and compare every dated forecast and table."""

import contextlib
import io
import json
import os
import shutil
import tempfile
import warnings
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "Dividend yield": "dy",
    "Earnings yield": "ep",
    "Treasury-bill rate": "tbl",
    "Term spread": "tms",
}


def run():
    if any(find_spec(name) is None for name in ("IPython", "jinja2")):
        raise SystemExit(
            "Install the notebook audit dependencies: python -m pip install -r requirements-notebook.txt"
        )
    cells = json.loads((ROOT / "notebooks/monthly_extension.ipynb").read_text())[
        "cells"
    ]
    forecast = pd.read_csv(ROOT / "results/monthly_forecasts.csv")
    scores = pd.read_csv(ROOT / "results/forecast_scores.csv")
    scores = scores[scores.horizon == "monthly"].set_index(["signal", "window"])
    ns = {"__name__": "__main__"}
    with (
        tempfile.TemporaryDirectory() as folder,
        contextlib.chdir(folder),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        shutil.copy2(ROOT / "data/raw/PredictorData2025.xlsx", folder)
        for i, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                # Run the supplied notebook cells in display order, preserving their shared namespace.
                exec(compile("".join(cell["source"]), f"notebook_cell_{i}", "exec"), ns)  # noqa: S102
        for name in ("monthly_oos_summary", "monthly_matched_rolling"):
            assert (Path("tables") / (name + ".tex")).stat().st_size > 100
        assert Path("figures/monthly_cse_gain.pdf").stat().st_size > 1000
    nb = ns["forecast_log"].copy()
    nb["target"] = nb.target_month.astype(str)
    nb["window"] = nb.window.str.lower()
    both = forecast.merge(
        nb,
        left_on=["target", "window", "signal"],
        right_on=["target", "window", "predictor"],
        suffixes=("_code", "_notebook"),
        validate="one_to_one",
    )
    assert len(both) == 2160 and len(nb) == len(both)
    np.testing.assert_allclose(both.forecast_code, both.forecast_notebook, atol=3e-15)
    np.testing.assert_allclose(both.actual_code, both.actual_notebook, atol=3e-15)
    for label, nb_row in ns["scores"].iterrows():
        s = NAMES[label]
        a = scores.loc[(s, "expanding")]
        b = scores.loc[(s, "rolling")]
        t = ns["matched_results"].loc[label]
        np.testing.assert_allclose(
            nb_row.to_numpy(dtype=float),
            [
                a.rmse_pp,
                b.rmse_pp,
                a.r2_common_pct,
                ns["clark_west_test"](
                    ns["actual_y"], ns["bench_pred"], ns["preds"][(s, "Expanding")]
                )[0],
                a.cw_p_iid,
                b.r2_common_pct,
                100 * (b.rmse_pp - a.rmse_pp),
                a.window_loss_p_iid,
            ],
            atol=4e-11,
        )
        np.testing.assert_allclose(
            t.iloc[[0, 1, 3]].to_numpy(dtype=float),
            [b.rmse_pp, b.r2_matched_pct, b.cw_p_iid],
            atol=4e-11,
        )
    print(
        "Re-ran eight code cells, verified 2,160 original notebook entries, both score tables and exports."
    )


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid escape sequence")
        run()
