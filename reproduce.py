"""Rebuild the tables, ledgers, figures and optional LaTeX report."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import events
import exhibits
import forecast
from sources import RAW, verify, workbooks

CPI_SHA256 = "be79c36177376cdd47539b6ab1e85fab06e086d2a8487cc71e29298741aaf8b7"


def typeset(report):
    # Pin the PDF build clock to the study revision for repeatable typesetting.
    build_env = dict(os.environ, SOURCE_DATE_EPOCH="1796688000")
    if shutil.which("tectonic"):
        subprocess.run(["tectonic", "paper.tex"], cwd=report, check=True, env=build_env)
    elif shutil.which("latexmk"):
        subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
            cwd=report,
            env=build_env,
            check=True,
        )
    elif shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                cwd=report,
                env=build_env,
                check=True,
            )
    else:
        raise RuntimeError("Install Tectonic or a LaTeX distribution to build the PDF.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing Goyal workbooks and verify both hashes.",
    )
    cli.add_argument(
        "--check",
        action="store_true",
        help="Independently verify forecasts and event-study slopes.",
    )
    cli.add_argument("--pdf", action="store_true", help="Compile the English LaTeX report.")
    args = cli.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    source = ROOT / "data" / "cpi_events.csv"
    workbooks(RAW, fetch=args.fetch)
    verify(source, CPI_SHA256)
    forecast.run(RAW, results)
    trading_day_events = events.run(source, results)
    exhibits.run(results, ROOT / "report" / "generated", trading_day_events)
    if args.check:
        sys.path.insert(0, str(ROOT / "tests"))
        from check_results import run

        run()
    if args.pdf:
        typeset(ROOT / "report")
    print(
        "Rebuilt results/ and report/generated/" + (" and report/paper.pdf." if args.pdf else ".")
    )


if __name__ == "__main__":
    main()
