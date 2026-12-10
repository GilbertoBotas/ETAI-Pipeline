"""Export validation-fold importance and local explanations for a fitted pipeline."""

import re
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src.evaluate import build_scorers


def input_columns(preprocessing):
    indicators = [f"{name}_was_missing" for name in preprocessing.get("mnar_indicator_sources", [])]
    return preprocessing["numeric_features"] + preprocessing["categorical_features"] + indicators


def model_input(pipeline, X):
    """Keep the names in the same order as the classifier's actual inputs."""
    preprocessor = pipeline.named_steps["prep"]
    names = preprocessor.get_feature_names_out().tolist()
    _, _, raw_names = next(transformer for transformer in preprocessor.transformers_
                           if transformer[0] == "categorical")
    categorical = preprocessor.output_indices_["categorical"]
    if len(raw_names) == categorical.stop - categorical.start and raw_names:
        # category_encoders sees unnamed arrays after SimpleImputer in this repo.
        encoded_names = names[categorical]
        if all(name.split("__", 1)[-1].isdigit() for name in encoded_names):
            names[categorical] = [f"categorical__{name}" for name in raw_names]
    if "anomaly" in pipeline.named_steps:
        names = pipeline.named_steps["anomaly"].get_feature_names_out(names).tolist()
    if "select" in pipeline.named_steps:
        selected = pipeline.named_steps["select"].get_support()
        names = np.asarray(names)[selected].tolist()
    short_names = [name.split("__", 1)[-1] for name in names]
    if len(set(short_names)) == len(short_names):
        names = short_names
    return pd.DataFrame(pipeline[:-1].transform(X), columns=names, index=X.index)


def permutation_importances(pipeline, X, y, cv, metric, columns, repeats, seed):
    """Refit the selected recipe in each fold and shuffle only validation rows."""
    scorer = build_scorers([metric])[metric]
    drops = []
    for train, validation in cv.split(X, y):
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            fitted, X.iloc[validation][columns], y.iloc[validation],
            scoring=scorer, n_repeats=repeats, random_state=seed,
        )
        drops.append(result.importances_mean)
    return pd.DataFrame({
        "importance": np.mean(drops, axis=0),
        "std": np.std(drops, axis=0, ddof=1),
    }, index=columns).sort_values("importance", ascending=False)


def shap_explanation(pipeline, X, background, settings, *, limit_fallback=False):
    """Explain positive-class probabilities using TreeSHAP or model-agnostic SHAP."""
    values = model_input(pipeline, X)
    seed = settings.get("random_state", 42)
    reference = background.sample(min(len(background), settings.get("n_background", 100)), random_state=seed)
    reference = model_input(pipeline, reference).to_numpy()
    model = pipeline.named_steps["model"]

    def probability(rows):
        return model.predict_proba(rows)[:, 1]

    def check(explanation):
        if explanation.values.ndim == 3:
            explanation = explanation[:, :, 1]
        reconstructed = explanation.base_values + explanation.values.sum(axis=1)
        if not np.allclose(reconstructed, probability(values.to_numpy()), atol=1e-5, rtol=0):
            raise ValueError("SHAP values do not reconstruct the positive-class probabilities")
        return explanation

    try:
        explainer = shap.TreeExplainer(
            model, data=reference, feature_names=values.columns.tolist(),
            feature_perturbation="interventional", model_output="probability",
        )
        explanation = check(explainer(values.to_numpy()))
        method = "TreeSHAP"
    except (shap.utils._exceptions.ExplainerError, ValueError, TypeError, NotImplementedError, AttributeError) as error:
        warnings.warn(f"Using model-agnostic SHAP for {type(model).__name__}: {error}", stacklevel=2)
        if limit_fallback:
            values = values.head(settings.get("fallback_rows", 80))
        explainer = shap.PermutationExplainer(
            probability, reference, feature_names=values.columns.tolist(), seed=seed,
        )
        explanation = check(explainer(values.to_numpy(), max_evals=5 * (2 * values.shape[1] + 1), silent=True))
        method = "Permutation SHAP"
    return explanation, values.index, method


def lime_explanations(pipeline, background, rows, preprocessing, settings):
    """Encode categories for LIME and decode the perturbations for the full pipeline."""
    columns = input_columns(preprocessing)
    numeric = preprocessing["numeric_features"]
    categorical = [column for column in columns if column not in numeric]
    medians = background[numeric].median().fillna(0)
    data = pd.concat([background[columns], rows[columns]], ignore_index=True)
    encoded = data.copy()
    encoded[numeric] = data[numeric].fillna(medians)
    categories = {}
    for column in categorical:
        encoded[column], categories[column] = pd.factorize(data[column], use_na_sentinel=False)

    categorical_indices = [columns.index(column) for column in categorical]
    explainer = LimeTabularExplainer(
        encoded.iloc[:len(background)].to_numpy(dtype=float), feature_names=columns,
        class_names=["No reoffending", "Reoffending"],
        categorical_features=categorical_indices,
        categorical_names={
            index: ["(missing)" if pd.isna(value) else str(value) for value in categories[columns[index]]]
            for index in categorical_indices
        },
        random_state=settings.get("random_state", 42),
    )
    explanations = []
    for index, (_, original) in enumerate(rows.iterrows(), len(background)):
        missing_numeric = [column for column in numeric if pd.isna(original[column])]

        def predict_proba(samples):
            decoded = pd.DataFrame(samples, columns=columns)
            for column in categorical:
                decoded[column] = categories[column].take(decoded[column].astype(int).to_numpy()).to_numpy()
            for column in missing_numeric:
                decoded[column] = decoded[column].mask(decoded[column] == medians[column])
            return pipeline.predict_proba(decoded)

        point = encoded.iloc[index].to_numpy(dtype=float)
        if not np.allclose(predict_proba(point[None, :]), pipeline.predict_proba(rows.iloc[[index - len(background)]])):
            raise ValueError("LIME's encoded row does not match the original pipeline prediction")
        explanations.append(explainer.explain_instance(
            point, predict_proba, labels=(1,),
            num_features=min(len(columns), settings.get("lime_num_features", 5)),
        ))
    return explanations


def _save_figure(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_rankings(table, metric, destination):
    shown = table.head(20).iloc[::-1]
    figure, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(11, .38 * len(shown) + 2),
                                        layout="constrained")
    left.barh(shown.index, shown["importance"].fillna(0), xerr=shown["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=.8)
    left.set(title="Permutation importance", xlabel=f"Mean drop in {metric}")
    right.barh(shown.index, shown["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set(title="SHAP importance", xlabel="Mean absolute change in probability")
    _save_figure(figure, destination)


def explain_global(pipeline, X, y, cv, config, destination):
    settings = config["explain"]
    seed = settings.get("random_state", 42)
    metric = config["cv"]["selection_metric"]
    importance = permutation_importances(
        pipeline, X, y, cv, metric, input_columns(config["preprocessing"]),
        settings.get("n_repeats", 5), seed,
    )
    sample = X.sample(min(len(X), settings.get("n_rows", 1000)), random_state=seed)
    explanation, explained_index, method = shap_explanation(pipeline, sample, X, settings, limit_fallback=True)
    absolute_shap = pd.Series(np.abs(explanation.values).mean(axis=0),
                              index=explanation.feature_names, name="mean_abs_shap")
    table = importance.join(absolute_shap, how="outer").sort_values("importance", ascending=False)
    table.to_csv(destination / "rankings.csv", index_label="feature")

    shown = importance.head(20).iloc[::-1]
    figure, ax = plt.subplots(figsize=(8, .38 * len(shown) + 2), layout="constrained")
    ax.barh(shown.index, shown["importance"], xerr=shown["std"], color="#2a78d6")
    ax.axvline(0, color="grey", linewidth=.8)
    ax.set(title="Permutation importance on validation folds", xlabel=f"Mean drop in {metric}")
    _save_figure(figure, destination / "permutation_importance.png")
    plot_rankings(table, metric, destination / "rankings.png")

    for name, plot in (("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)):
        plot(explanation, max_display=15, show=False)
        _save_figure(plt.gcf(), destination / f"{name}.png")

    for feature in settings.get("dependence_features", []):
        if feature not in explanation.feature_names or feature not in X:
            warnings.warn(f"Skipping SHAP dependence for {feature}: the final model has no matching input",
                          stacklevel=2)
            continue
        x = sample.loc[explained_index, feature]
        contribution = explanation[:, feature].values
        figure, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.scatter(x, contribution, s=12, alpha=.35, color="#2a78d6")
        ax.axhline(0, color="grey", linewidth=.8)
        ax.set(title=f"SHAP dependence for {feature}", xlabel=f"{feature} (original units)",
               ylabel="Contribution to reoffending probability")
        _save_figure(figure, destination / f"shap_dependence_{feature}.png")

    return (f"Global explanations · {len(explained_index)} development rows · {method}\n"
            f"Permutation importance uses validation-fold drops in {metric}.\n"
            + table.to_string(float_format=lambda value: f"{value:.5f}", na_rep=""))


def plot_person(row_id, probability, base, contributions, lime, destination):
    shown = contributions.nlargest(8, "magnitude").iloc[::-1]
    rules = pd.Series(dict(lime.as_list(label=1))).iloc[::-1]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, .48 * max(len(shown), len(rules)) + 2),
                                        layout="constrained")
    labels = [f"{name} = {value}" for name, value in zip(shown.index, shown["value"])]
    for ax, names, weights in ((left, labels, shown["shap"]), (right, rules.index, rules.to_numpy())):
        bars = ax.barh(names, weights, color=np.where(weights > 0, "#d6336c", "#2a78d6"))
        ax.bar_label(bars, fmt="%+.3f", padding=3)
        ax.axvline(0, color="grey", linewidth=.8)
        ax.margins(x=.25)
    left.set(title=f"SHAP · baseline {base:.1%}", xlabel="Contribution to reoffending probability")
    right.set(title=f"LIME · local prediction {lime.local_pred[0]:.1%} · fidelity R² {lime.score:.2f}",
              xlabel="Weight in the local model")
    figure.suptitle(f"Row {row_id} · predicted probability {probability:.1%}")
    _save_figure(figure, destination)


def explain_rows(pipeline, X, rows, config, destination):
    if rows.empty:
        return ""
    explanation, _, method = shap_explanation(pipeline, rows, X, config["explain"])
    limes = lime_explanations(pipeline, X, rows, config["preprocessing"], config["explain"])
    probabilities = pipeline.predict_proba(rows)[:, 1]
    report = [f"Local explanations · {method}"]
    for position, (row_id, lime, probability) in enumerate(zip(rows.index, limes, probabilities)):
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(row_id))
        person = explanation[position]
        original = rows.iloc[position]
        person.data = np.array([original.get(feature, round(value, 3))
                                for feature, value in zip(person.feature_names, person.data)], dtype=object)
        contributions = pd.DataFrame({"value": person.data, "shap": person.values,
                                      "magnitude": np.abs(person.values)}, index=person.feature_names)
        shap.plots.waterfall(person, max_display=10, show=False)
        _save_figure(plt.gcf(), destination / f"shap_waterfall_{name}.png")
        _save_figure(lime.as_pyplot_figure(label=1), destination / f"lime_{name}.png")
        plot_person(row_id, probability, person.base_values, contributions, lime, destination / f"person_{name}.png")

        report.append(f"\nRow {row_id} · probability {probability:.5f} · SHAP baseline {person.base_values:.5f}")
        report.extend(f"  SHAP {feature} = {row.value}: {row.shap:+.5f}"
                      for feature, row in contributions.nlargest(5, "magnitude").iterrows())
        report.append(f"  LIME local prediction {lime.local_pred[0]:.5f} · fidelity R² {lime.score:.3f}")
        report.extend(f"  LIME {rule}: {weight:+.5f}" for rule, weight in lime.as_list(label=1))
    return "\n".join(report)
