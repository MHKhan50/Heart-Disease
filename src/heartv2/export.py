"""Export the fitted logistic-regression pipeline as plain JSON.

The JSON holds every number the pipeline uses (imputation values, scaling,
one-hot categories, coefficients), so the model can be read, audited and run
without scikit-learn. ``predict_proba_json`` re-implements the pipeline in
NumPy; ``export_pipeline`` refuses to write a file whose predictions differ
from scikit-learn's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def _f(x) -> list:
    return [None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in np.asarray(x, dtype=float)]


def pipeline_to_dict(pipe: Pipeline) -> dict:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    blocks = {}
    for name, step, cols in prep.transformers_:
        if name == "remainder" or step == "drop":
            continue
        if name == "num":
            imp, sc = step.named_steps["impute"], step.named_steps["scale"]
            blocks["num"] = {"columns": list(cols), "fill": _f(imp.statistics_),
                             "indicator_for": [cols[i] for i in imp.indicator_.features_] if imp.indicator_ else [],
                             "mean": _f(sc.mean_), "scale": _f(sc.scale_)}
        elif name == "bin":
            blocks["bin"] = {"columns": list(cols), "fill": _f(step.statistics_),
                             "indicator_for": [cols[i] for i in step.indicator_.features_] if step.indicator_ else []}
        elif name == "cat":
            imp, oh = step.named_steps["impute"], step.named_steps["onehot"]
            blocks["cat"] = {"columns": list(cols), "fill": float(imp.fill_value),
                             "categories": [_f(c) for c in oh.categories_]}
    names = list(prep.get_feature_names_out())
    return {
        "format": "heartv2-logreg/1",
        "order": ["num", "bin", "cat"],
        "blocks": blocks,
        "feature_names": names,
        "coef": _f(model.coef_.ravel()),
        "intercept": float(model.intercept_[0]),
        "classes": [int(c) for c in model.classes_],
    }


def _design(spec: dict, df: pd.DataFrame) -> np.ndarray:
    parts = []
    b = spec["blocks"]
    if "num" in b:
        n = b["num"]
        x = df[n["columns"]].to_numpy(dtype=float)
        miss = np.isnan(x)
        x = np.where(miss, np.array(n["fill"], dtype=float), x)
        ind = np.column_stack([miss[:, n["columns"].index(c)] for c in n["indicator_for"]]).astype(float) \
            if n["indicator_for"] else np.empty((len(df), 0))
        z = np.hstack([x, ind])
        parts.append((z - np.array(n["mean"])) / np.array(n["scale"]))
    if "bin" in b:
        n = b["bin"]
        x = df[n["columns"]].to_numpy(dtype=float)
        miss = np.isnan(x)
        x = np.where(miss, np.array(n["fill"], dtype=float), x)
        ind = np.column_stack([miss[:, n["columns"].index(c)] for c in n["indicator_for"]]).astype(float) \
            if n["indicator_for"] else np.empty((len(df), 0))
        parts.append(np.hstack([x, ind]))
    if "cat" in b:
        n = b["cat"]
        for col, cats in zip(n["columns"], n["categories"]):
            v = df[col].to_numpy(dtype=float)
            v = np.where(np.isnan(v), n["fill"], v)
            parts.append(np.column_stack([(v == c).astype(float) for c in cats]))
    return np.hstack(parts)


def predict_proba_json(spec: dict, df: pd.DataFrame) -> np.ndarray:
    """Probability of heart disease (class 1) using only the JSON numbers."""
    logit = _design(spec, df) @ np.array(spec["coef"]) + spec["intercept"]
    return 1.0 / (1.0 + np.exp(-logit))


def export_pipeline(pipe: Pipeline, df: pd.DataFrame, path: str | Path, tol: float = 1e-9) -> float:
    """Write the JSON and return the largest difference from scikit-learn on ``df``."""
    spec = pipeline_to_dict(pipe)
    diff = float(np.max(np.abs(predict_proba_json(spec, df) - pipe.predict_proba(df)[:, 1])))
    if diff > tol:
        raise ValueError(f"JSON model differs from scikit-learn by {diff:.2e}")
    Path(path).write_text(json.dumps(spec, indent=1))
    return diff
