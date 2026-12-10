from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]


def window_features(part: pd.DataFrame) -> dict[str, float]:
    mag = np.sqrt(part["ax"] ** 2 + part["ay"] ** 2 + part["az"] ** 2)
    return {
        "mag_mean": float(mag.mean()),
        "mag_std": float(mag.std(ddof=1)),
        "mag_range": float(mag.max() - mag.min()),
        "ax_mean": float(part["ax"].mean()),
        "ay_mean": float(part["ay"].mean()),
        "az_mean": float(part["az"].mean()),
    }


def make_windows(df: pd.DataFrame, size: int = 100, step: int = 100) -> pd.DataFrame:
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be > 0")

    rows: list[dict[str, object]] = []
    for rid in sorted(df["recording_id"].unique()):
        g = df[df["recording_id"] == rid].reset_index(drop=True)
        start = 0
        while start + size <= len(g):
            part = g.iloc[start : start + size]
            row: dict[str, object] = {
                "recording_id": rid,
                "subject_id": part["subject_id"].iloc[0],
                "activity": part["activity"].iloc[0],
                "start": start,
            }
            row.update(window_features(part))
            rows.append(row)
            start += step

    return pd.DataFrame(rows, columns=["recording_id", "subject_id", "activity", "start", *FEATURES])
