"""Cleaning, feature preparation, and the development/test split.

The sensitive attribute stays out of model inputs and remains available for
the final fairness report. Learned preprocessing is fit inside each CV fold.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from category_encoders import CountEncoder, TargetEncoder
from src.data_diagnosis import flag_invalid_values

def _canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col not in out.columns:
            continue
        cleaned = out[col].astype(str).str.strip()
        lowered = cleaned.str.lower()
        canonical = lowered.map(mapping).fillna(cleaned)
        out[col] = canonical.mask(
            cleaned.isin(placeholder_tokens) | canonical.isin(placeholder_tokens) | out[col].isna(),
            np.nan,
        )
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict, *, deduplicate: bool = True) -> pd.DataFrame:
    """
    Applies this week's diagnosis: category cleanup, domain-rule/placeholder -> NaN
    conversion, de-duplication, and redundant-column removal. Target-agnostic -- safe
    to call on label-free inference data, since none of this depends on a target column.
    """
    out = df.copy()
    placeholder_tokens = set(diagnostics_config.get("placeholder_tokens", []))

    # numeric columns that load as text purely because of a placeholder token
    for col in diagnostics_config.get("numeric_text_columns", []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    category_maps = dict.fromkeys(diagnostics_config.get("categorical_columns", []), {})
    category_maps.update(diagnostics_config.get("canonical_categories", {}))
    out = _canonicalize_categories(out, category_maps, placeholder_tokens)

    if deduplicate:
        out = out.drop_duplicates()
        id_column = diagnostics_config.get("id_column")
        if id_column and id_column in out.columns:
            out = out.drop_duplicates(subset=id_column, keep="first")

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    out = out.drop(columns=columns_to_drop)

    return out


def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Adds a `<col>_was_missing` flag for each MNAR-diagnosed column, before that
    column gets imputed -- so a model can still see the pattern even though the fill
    value itself (median/mode) can't carry it. Target-agnostic."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add fixed-formula features without learning statistics from any rows."""
    out = df.copy()
    adult_years = (out["age"] - 17).clip(lower=1)
    out["priors_per_adult_year"] = out["priors_count"] / adult_years
    juvenile_cols = ["juv_fel_count", "juv_misd_count", "juv_other_count"]
    out["juvenile_offense_total"] = out[juvenile_cols].sum(axis=1, min_count=3)
    out["age_priors_interaction"] = out["age"] * out["priors_count"]
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Returns (X, y, extras). `y` is `None` and `extras` has no target column when called
    on label-free inference data -- nothing downstream requires the target to be present.
    """
    target = data_config["target"]
    sensitive_attr = data_config["sensitive_attr"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    y = df[target] if target in df.columns else None

    extras_cols = [c for c in [sensitive_attr, "score_text"] if c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target, sensitive_attr}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y, extras


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(
        max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(
            n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
            random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}
_ENCODERS = {
    "onehot": lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda: TargetEncoder(handle_unknown="value", handle_missing="value"),
}


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Factory: builds a leak-safe ColumnTransformer for this week's chosen encoder/scaler
    pair -- read from `config.yaml`'s `preprocessing` section (found by the empirical
    grid in 02_preprocessing.ipynb, not hardcoded here). Every encoder tolerates unseen
    categories at transform time; fit happens on the training fold only, via the
    surrounding sklearn Pipeline's own fit/transform discipline.
    """
    encoder_name = preprocessing_config["encoder"]
    scaler_name = preprocessing_config["scaler"]
    numeric_features = preprocessing_config["numeric_features"]
    categorical_features = preprocessing_config["categorical_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[scaler_name]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[encoder_name]()

    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")
    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](
            imputation, preprocessing_config.get("random_state"))),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])

    indicator_cols = [f"{c}_was_missing" for c in mnar_indicator_sources]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("indicators", "passthrough", indicator_cols),
    ])


class AnomalyScore(TransformerMixin, BaseEstimator):
    """Append a score learned from training rows; LOF uses scaled numeric columns only."""

    def __init__(self, method="isolation_forest", n_neighbors=128, random_state=None, n_numeric=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.n_numeric = n_numeric

    def _detector_input(self, X):
        values = np.asarray(X)
        return values[:, :self.n_numeric] if self.method == "lof" else values

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            if self.n_numeric is None or self.n_numeric < 1:
                raise ValueError("LOF needs at least one scaled numeric feature")
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}")
        self.detector_.fit(self._detector_input(X))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if self.method == "lof":
            return np.column_stack((X, -self.detector_.negative_outlier_factor_))
        return self.transform(X)

    def transform(self, X):
        return np.column_stack((X, -self.detector_.score_samples(self._detector_input(X))))

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """
    Stratified split of X, y, and the extras frame together, preserving row
    alignment. Cross-validation uses development rows only; the final test
    rows are reserved for assessment after model selection.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test
