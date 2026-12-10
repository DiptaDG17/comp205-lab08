import numpy as np
import pandas as pd
import pytest

from activity.evaluate import bootstrap_ci
from activity.windows import FEATURES, make_windows


def test_make_windows_validation_and_recording_boundaries():
    with pytest.raises(ValueError):
        make_windows(pd.DataFrame(), size=0, step=10)
    with pytest.raises(ValueError):
        make_windows(pd.DataFrame(), size=10, step=0)

    rows = []
    for rec_id in ["r1", "r2"]:
        for i in range(15):
            rows.append(
                {
                    "recording_id": rec_id,
                    "subject_id": "s1",
                    "activity": "walking",
                    "t_ms": i * 20,
                    "ax": 0.1 * i,
                    "ay": 0.2,
                    "az": 9.8,
                }
            )
    df = pd.DataFrame(rows)
    win = make_windows(df, size=10, step=10)

    assert len(win) == 2
    assert list(win["recording_id"]) == ["r1", "r2"]
    assert list(win["start"]) == [0, 0]
    assert all(col in win.columns for col in FEATURES)


def test_bootstrap_ci_deterministic_and_ordered():
    y_true = np.array(["sitting", "sitting", "walking", "walking", "standing", "standing"])
    y_pred = np.array(["sitting", "walking", "walking", "walking", "standing", "sitting"])
    groups = np.array(["s1", "s1", "s2", "s2", "s3", "s3"])

    res1 = bootstrap_ci(y_true, y_pred, groups, n_boot=200, seed=42, level=0.95)
    res2 = bootstrap_ci(y_true, y_pred, groups, n_boot=200, seed=42, level=0.95)

    assert res1 == res2
    point, low, high = res1
    assert 0.0 <= low <= point <= high <= 1.0