"""Compare Week 10 numeric imputers on the same COMPAS development folds."""

from copy import deepcopy
from pathlib import Path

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
    X_dev, _, y_dev, _, _, _ = split_dev_test(
        X, y, extras, config["test_set"]["size"], config["test_set"]["random_state"])
    cv_config = config["cv"]
    folds = StratifiedKFold(
        n_splits=cv_config["n_splits"], shuffle=cv_config["shuffle"],
        random_state=cv_config["random_state"] if cv_config["shuffle"] else None)
    model = next(item for item in config["models"] if item["type"] == "xgboost")
    scores = {}
    for strategy in ("median", "knn", "iterative", "random_forest"):
        preprocessing = deepcopy(config["preprocessing"])
        preprocessing["imputation"]["numeric_strategy"] = strategy
        pipeline = build_pipeline(preprocessing, model)
        result, _ = cross_validate_pipeline(
            pipeline, X_dev, y_dev, folds, build_scorers(["roc_auc"]), "roc_auc", 1)
        scores[strategy] = result["validation"]
        print(f"{strategy}: ROC-AUC {scores[strategy].mean():.4f}", flush=True)

    rows = []
    for strategy, values in scores.items():
        paired = corrected_paired_test(values, scores["median"], 1 / (folds.n_splits - 1))
        rows.append({
            "imputer": strategy,
            "roc_auc_mean": values.mean(),
            "roc_auc_sd": values.std(ddof=1),
            "advantage_over_median": paired["mean_diff"],
            "corrected_p_value": paired["p_value"],
            **{f"fold_{i}": score for i, score in enumerate(values, 1)},
        })
    output = Path("results/imputer_comparison.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved paired comparison to {output}")


if __name__ == "__main__":
    main()
