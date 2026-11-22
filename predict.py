"""Predict every row of an unlabeled CSV with the saved pipeline and threshold."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml

from main import prepare_dataset
from src.preprocessing import split_features_target


def predict(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return IDs, positive-class probabilities, and thresholded predictions."""
    config = bundle["config"]
    id_column = config["diagnostics"]["id_column"]
    engineered = set(config.get("feature_engineering", {}).get("columns", []))
    required = {id_column, *config["preprocessing"]["categorical_features"]}
    required.update(set(config["preprocessing"]["numeric_features"]) - engineered)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    clean = prepare_dataset(df, config, deduplicate=False)
    X, _, _ = split_features_target(
        clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
    probability = bundle["pipeline"].predict_proba(X)[:, 1]
    threshold = bundle["threshold"]
    return pd.DataFrame({
        id_column: df[id_column].to_numpy(),
        "probability": probability,
        "prediction": (probability >= threshold).astype(int),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV of new people; no target column required")
    parser.add_argument("output", nargs="?", default="predictions.csv")
    parser.add_argument("--config", default="config.yaml", help="config containing output.model_path")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        current_config = yaml.safe_load(handle)
    model_path = Path(current_config["output"]["model_path"])
    bundle = joblib.load(model_path)
    predictions = predict(pd.read_csv(args.input), bundle)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination, index=False, float_format="%.17g")
    print(f"Saved {len(predictions)} predictions to {destination} "
          f"using threshold {bundle['threshold']:.2f}")


if __name__ == "__main__":
    main()
