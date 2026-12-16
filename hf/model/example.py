"""Predict with the released model, with or without scikit-learn."""
import json

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "MHkhan50/heart-disease-uci-logreg"
cfg = json.load(open(hf_hub_download(REPO, "config.json")))     # feature order and file names
x = pd.DataFrame([dict(age=58, sex=1, cp=3, trestbps=140, chol=211, fbs=0, restecg=2,
                       thalach=165, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3)])[cfg["features"]].astype(float)

# 1) scikit-learn pipeline
import joblib
pipe = joblib.load(hf_hub_download(REPO, "model.joblib"))
print("joblib:", pipe.predict_proba(x)[:, 1])

# 2) the same model from plain JSON (no scikit-learn needed)
spec = json.load(open(hf_hub_download(REPO, "model.json")))
b, parts = spec["blocks"], []
for key in ("num", "bin"):
    v = x[b[key]["columns"]].to_numpy(float)
    miss = np.isnan(v)
    v = np.where(miss, b[key]["fill"], v)
    ind = [miss[:, b[key]["columns"].index(c)] for c in b[key]["indicator_for"]]
    z = np.column_stack([v, *ind]) if ind else v
    parts.append((z - b[key]["mean"]) / np.array(b[key]["scale"]) if key == "num" else z)
for col, cats in zip(b["cat"]["columns"], b["cat"]["categories"]):
    v = np.nan_to_num(x[col].to_numpy(float), nan=b["cat"]["fill"])
    parts.append(np.column_stack([v == c for c in cats]))
logit = np.hstack(parts).astype(float) @ spec["coef"] + spec["intercept"]
print("json:  ", 1 / (1 + np.exp(-logit)))
