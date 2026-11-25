"""Compare no anomaly score, Isolation Forest, and numeric-only LOF on paired folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from main import load_config, prepare_dataset
from src.data import load_data
from src.evaluate import build_scorers, corrected_paired_test, cross_validate_pipeline
from src.model import build_pipeline
from src.preprocessing import split_dev_test, split_features_target


def main():
    config = load_config()
    clean = prepare_dataset(load_data(config["data"]["path"]), config)
    X, y, extras = split_features_target(
        clean, config["data"], config["preprocessing"]["mnar_indicator_sources"])
    X, _, y, _, _, _ = split_dev_test(
        X, y, extras, config["test_set"]["size"], config["test_set"]["random_state"])
    cv_config = config["cv"]
    cv = StratifiedKFold(
        n_splits=cv_config["n_splits"], shuffle=cv_config["shuffle"],
        random_state=cv_config["random_state"] if cv_config["shuffle"] else None)
    model = next(item for item in config["models"] if item["type"] == "xgboost")
    scores = {}
    rows = []
    for method in ("none", "isolation_forest", "lof"):
        pipeline = build_pipeline(
            config["preprocessing"], model,
            anomaly_config={"method": method, "n_neighbors": config["anomaly"]["n_neighbors"], "random_state": 42})
        folds, _ = cross_validate_pipeline(
            pipeline, X, y, cv, build_scorers(["roc_auc"]), "roc_auc", 1)
        scores[method] = folds["validation"]
        print(f"{method}: ROC-AUC {scores[method].mean():.4f}", flush=True)

        if method != "none":
            fitted = pipeline.fit(X, y)
            detector = fitted["anomaly"]
            Z = fitted["prep"].transform(X)
            if method == "lof":
                anomaly_score = -detector.detector_.negative_outlier_factor_
            else:
                anomaly_score = -detector.detector_.score_samples(Z)
            top = anomaly_score >= np.quantile(anomaly_score, 0.95)
            top_rate = float(y.iloc[np.flatnonzero(top)].mean())
            print(f"  top 5% reoffending {top_rate:.3f}; overall {y.mean():.3f}", flush=True)
        else:
            top_rate = np.nan
        rows.append({"method": method, "lof_k": config["anomaly"]["n_neighbors"] if method == "lof" else None,
                     "top_5pct_reoffending": top_rate})

    for row in rows:
        values = scores[row["method"]]
        paired = corrected_paired_test(values, scores["none"], 1 / (cv.n_splits - 1))
        row.update({
            "roc_auc_mean": float(values.mean()),
            "roc_auc_sd": float(values.std(ddof=1)),
            "advantage_over_none": paired["mean_diff"],
            "corrected_p_value": paired["p_value"],
            "overall_reoffending": float(y.mean()),
            **{f"fold_{i}": float(score) for i, score in enumerate(values, 1)},
        })
    output = Path("results/anomaly_comparison.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
