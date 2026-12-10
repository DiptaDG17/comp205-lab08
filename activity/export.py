from __future__ import annotations

import json
from pathlib import Path

from sklearn.pipeline import Pipeline

from activity.windows import FEATURES


def model_to_dict(pipeline: Pipeline) -> dict:
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]
    return {
        "features": list(FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": clf.classes_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def export_model(pipeline: Pipeline, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model_to_dict(pipeline), f)
