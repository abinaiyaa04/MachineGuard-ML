from pathlib import Path
import zipfile
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def find_csv():
    if not RAW_DIR.exists():
        return None
    candidates = sorted(RAW_DIR.rglob("*.csv"), key=lambda p: ("metropt3" in p.name.lower(), p.stat().st_size), reverse=True)
    candidates = [p for p in candidates if p.name.lower() != "sample.csv"]
    return candidates[0] if candidates else None


def load_data(max_rows=None):
    path = find_csv()
    if path is None:
        return None
    frame = pd.read_csv(path, nrows=max_rows, low_memory=False)
    frame.columns = [str(c).strip() for c in frame.columns]
    return normalize(frame)


def normalize(frame):
    df = frame.copy()
    for c in list(df.columns):
        name = str(c).strip().lower()
        if name.startswith("unnamed:") or name in {"index", "rowid", "row_id"}:
            # Keep the source row index out of model features.
            df = df.drop(columns=[c])
    tcols = [c for c in df.columns if str(c).strip().lower() in {"timestamp", "date", "datetime", "time"}]
    if tcols:
        tc = tcols[0]
        df[tc] = pd.to_datetime(df[tc], errors="coerce")
        if not df[tc].is_monotonic_increasing:
            df = df.sort_values(tc).reset_index(drop=True)
    for c in df.columns:
        if c not in tcols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def numeric_columns(df):
    excluded = {"index", "id", "row_id"}
    return [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in excluded]


def time_column(df):
    cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    return cols[0] if cols else None


def documented_events():
    # Event windows as published in the UCI MetroPT-3 dataset documentation.
    rows = [
        ("Air leak 1", "2020-04-18 00:00:00", "2020-04-18 23:59:00", "High stress"),
        ("Air leak 2", "2020-05-29 23:30:00", "2020-05-30 06:00:00", "High stress"),
        ("Air leak 3", "2020-06-05 10:00:00", "2020-06-07 14:30:00", "High stress"),
        ("Air leak 4", "2020-07-15 14:30:00", "2020-07-15 19:00:00", "High stress"),
    ]
    return pd.DataFrame(rows, columns=["Event", "Start", "End", "Reported severity"])


def data_summary(path=None):
    path = path or find_csv()
    if path is None:
        return {"file": None, "size_mb": 0}
    return {"file": path.name, "size_mb": path.stat().st_size / (1024 * 1024)}
