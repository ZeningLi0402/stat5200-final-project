"""Reconstruct the locked event-level input from the calendar, BLS releases and exchange closes."""

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lxml import html
from sources import RAW, ROOT, download, verify

CALENDAR = (
    "https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/resolve/"
    "5cf3d34732b7995b3bc455139495257e64b2e1b4/forex_factory_cache.csv"
)
CALENDAR_SHA = "f4e92bca4168cfe6e4598d3d2a69ac933dfd6c7c94550e056498a418e3efaf5e"
SPX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv"
SESSIONS = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
DAILY_START, DAILY_END = "2006-12-20", "2025-03-28"


def official_change(text):
    """Read the printed SA headline. Early reports lead with an unadjusted figure."""
    for line in text.splitlines():
        if re.match(r"^\s*All items\s*[.\s]+[-+.\d]", line, re.IGNORECASE):
            numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)", line)
            if len(numbers) in (8, 9):
                return float(numbers[6])  # Table A's seventh and latest monthly change
    body = " ".join(text.split())
    headline = re.search(
        r"Consumer Price Index for All Urban Consumers\s*\(CPI.U\)\s*([^;]{0,180})",
        body,
        re.IGNORECASE,
    )
    if not headline or "before seasonal adjustment" in headline[1].lower()[:85]:
        raise ValueError(f"Check the SA headline in this BLS release: {body[:150]}")
    statement = headline[1]
    move = re.match(
        r"(?:increased|rose|advanced|decreased|declined|fell|dropped)\s+([0-9.]+)\s+percent",
        statement,
        re.IGNORECASE,
    )
    if move:
        return float(move[1]) * (
            -1 if re.match(r"decreased|declined|fell|dropped", statement, re.IGNORECASE) else 1
        )
    if re.match(
        r"(?:was |remained )?(?:unchanged|flat)|did not change|showed no change",
        statement,
        re.IGNORECASE,
    ):
        return 0.0
    raise ValueError(f"Unrecognized BLS headline: {statement}")


def bls_value(date, cache):
    url = f"https://www.bls.gov/news.release/archives/cpi_{date:%m%d%Y}.pdf"
    pdf = cache / "bls" / f"{date:%Y-%m-%d}.pdf"
    if not pdf.exists():
        download(url, pdf)
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "1", "-l", "3", str(pdf), "-"]
    ).decode()
    try:
        value = official_change(text)
        document = pdf
    except ValueError:
        # The November 2018 PDF has a defective text layer. Its official HTML
        # release preserves the headline and the same release date.
        url = url.removesuffix(".pdf") + ".htm"
        document = pdf.with_suffix(".htm")
        if not document.exists():
            download(url, document)
        pre = html.parse(str(document)).xpath("//pre")
        if not pre:
            raise ValueError(f"Missing official headline in {url}")
        value = official_change(pre[0].text_content())
    return value, url, sha256(document.read_bytes()).hexdigest()


def market_closes(cache):
    inputs = [(SPX, cache / "SPX_History.csv"), (SESSIONS, cache / "French_daily.zip")]
    for url, path in inputs:
        if not path.exists():
            download(url, path)
    frame = pd.read_csv(inputs[0][1])
    dates = pd.to_datetime(frame.DATE, format="%m/%d/%Y")
    price = pd.Series(frame.SPX.to_numpy(), index=dates).sort_index().loc[DAILY_START:DAILY_END]
    with ZipFile(inputs[1][1]) as archive:
        text = archive.read(archive.namelist()[0]).decode()
    dates = pd.DatetimeIndex(
        pd.to_datetime(re.findall(r"^(\d{8}),", text, re.MULTILINE), format="%Y%m%d")
    )
    sessions = dates[(dates >= DAILY_START) & (dates <= DAILY_END)]
    assert price.index.equals(sessions) and price.index.is_unique and (price > 0).all()
    return price


def construct(cache, workers=3):
    cal = cache / "forex_factory_cache.csv"
    if not cal.exists():
        download(CALENDAR, cal, CALENDAR_SHA)
    verify(cal, CALENDAR_SHA)
    columns = ["Currency", "Event", "DateTime", "Actual", "Forecast"]
    rows = pd.read_csv(cal, usecols=columns)
    rows = rows.loc[rows.Currency.eq("USD") & rows.Event.eq("CPI m/m")].copy()
    # The snapshot often encodes midnight as a placeholder. The BLS release-date
    # label is the date component. Converting that placeholder to ET would shift dates.
    rows.index = pd.DatetimeIndex(pd.to_datetime(rows.DateTime.str[:10]))
    rows = rows.sort_index()
    assert rows.index.to_period("M").equals(pd.period_range("2007-01", "2025-03", freq="M"))
    assert rows[["Actual", "Forecast"]].notna().all().all()
    prices = market_closes(cache)
    events = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        official = list(pool.map(lambda date: bls_value(date, cache), rows.index))
    for (date, row), (actual, url, digest) in zip(rows.iterrows(), official, strict=True):
        vendor = float(row.Actual.rstrip("%"))
        expected = float(row.Forecast.rstrip("%"))
        i = prices.index.searchsorted(date)
        before, event, after = prices.index[[i - 1, i, i + 5]]
        events.append(
            {
                "release_date": date.date(),
                "reference_month": str(date.to_period("M") - 1),
                "previous_session": before.date(),
                "event_session": event.date(),
                "fifth_session": after.date(),
                "closed": int(event != date),
                "bls_actual_pp": actual,
                "calendar_actual_pp": vendor,
                "forecast_pp": expected,
                "surprise_pp": round(actual - expected, 1),
                "event_return_pct": 100 * (prices.iloc[i] / prices.iloc[i - 1] - 1),
                "drift_return_pct": 100 * (prices.iloc[i + 5] / prices.iloc[i] - 1),
                "bls_url": url,
                "bls_document_sha256": digest,
            }
        )
    events = pd.DataFrame(events)
    assert np.all(
        pd.to_datetime(events.fifth_session)[:-1].to_numpy()
        < pd.to_datetime(events.previous_session)[1:].to_numpy()
    )
    return events


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=RAW)
    cli.add_argument("--out", type=Path, default=ROOT / "data" / "cpi_events.csv")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    result = construct(args.cache, args.workers)
    result.to_csv(args.out, index=False, float_format="%.10f")
    print(
        f"{len(result)} calendar entries, {result.closed.sum()} releases on equity-market closures."
    )
