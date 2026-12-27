import numpy as np
import pandas as pd


def evaluate(router, test: pd.DataFrame):
    routings = router.route_many(test["title"], test["body"])
    pred = np.array([r.team for r in routings])
    conf = np.array([r.confidence for r in routings])
    correct = pred == test["repo"].to_numpy()
    rows = []
    for c in range(5, 0, -1):
        m = conf == c
        if m.any():
            rows.append((c, int(m.sum()), float(correct[m].mean())))
    return {
        "accuracy": float(correct.mean()), "n": len(test),
        "by_confidence": rows, "pred": pred, "conf": conf, "correct": correct,
    }
