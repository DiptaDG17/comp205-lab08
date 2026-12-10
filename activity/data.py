from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["sitting", "standing", "walking", "stairs"]

_ACTIVITY_MAP = {
    "walk": "walking",
    "sit": "sitting",
    "stand": "standing",
    "stair": "stairs",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.drop_duplicates()
    out = out.sort_values(["recording_id", "t_ms"])
    out["activity"] = out["activity"].str.strip().str.lower().replace(_ACTIVITY_MAP)
    out["acc_mag"] = np.sqrt(out["ax"] ** 2 + out["ay"] ** 2 + out["az"] ** 2)
    out = out[out["ax"].notna() & out["ay"].notna() & out["az"].notna()]
    out = out[out["acc_mag"] <= 50]
    return out.reset_index(drop=True)


def load(path: str | Path) -> pd.DataFrame:
    return prepare(pd.read_csv(path))
