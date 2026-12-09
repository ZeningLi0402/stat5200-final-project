"""Pinned input downloads and checks for the forecasting workbooks."""

import argparse
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GOYAL = {
    "PredictorData.xls": (
        "1T0pCslc2vxMDt7EFGI0MJ6mndeQvObBT",
        "7917e2627d1daeb917bc3460ca9ad23be1d109c6b0e5370dbc92cecf3d16e20d",
    ),
    "PredictorData2025.xlsx": (
        "1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ",
        "8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872",
    ),
}


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(
            f"Source vintage differs for {path.name}. Use the documented exact vintage."
        )


def download(url, path, expected=None):
    """Install a download only after it finishes and passes the requested integrity check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with urlopen(url, timeout=90) as response, temp_path.open("wb") as target:
            while block := response.read(1 << 20):
                target.write(block)
        if expected:
            verify(temp_path, expected)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def workbooks(raw, fetch):
    for name, (file_id, expected) in GOYAL.items():
        path = raw / name
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(
                    f"{path} is missing. Run python src/sources.py or copy the dated workbook."
                )
            download(
                f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
                path,
                expected,
            )
        verify(path, expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-dir", type=Path, default=RAW)
    workbooks(cli.parse_args().raw_dir, fetch=True)
