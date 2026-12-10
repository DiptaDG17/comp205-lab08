from __future__ import annotations

import argparse

from activity.data import load
from activity.evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from activity.export import export_model
from activity.windows import FEATURES, make_windows


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--out", default="model.json")
    parser.add_argument("--step", type=int, default=100)
    args = parser.parse_args(argv)

    df = load(args.csv)
    windows = make_windows(df, step=args.step)
    model = make_model()

    scores = group_cv_scores(model, windows, n_splits=5)
    pred = out_of_fold(model, windows, n_splits=5)
    point, low, high = bootstrap_ci(windows["activity"], pred, windows["subject_id"])

    cv_mean = float(scores.mean())
    cv_std = float(scores.std())
    print(f"Group 5-fold macro-F1: {cv_mean:.3f} +/- {cv_std:.3f}")
    print(f"95% bootstrap CI: ({low:.3f}, {high:.3f}) [point={point:.3f}]")

    model.fit(windows[FEATURES], windows["activity"])
    export_model(model, args.out)

    return {"cv_mean": cv_mean, "cv_std": cv_std, "ci": (low, high)}


if __name__ == "__main__":
    main()
