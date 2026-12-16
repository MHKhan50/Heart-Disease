---
license: mit
tags:
  - tabular-classification
  - logistic-regression
  - heart-disease
  - external-validation
  - research
datasets:
  - uci/heart-disease
pipeline_tag: tabular-classification
metrics:
  - roc_auc
  - brier_score
---

# Heart disease logistic regression (UCI, four hospitals) — research model

A plain logistic regression trained on the 918 unique records of the UCI heart disease data from four hospitals (Cleveland, Hungary, Switzerland, VA Long Beach). It is the reference model of the paper:

> Hussain, M. (2026). *Duplicates, Hospital Shift and Missingness Shortcuts: A Leakage Audit and Leave-One-Hospital-Out Re-evaluation of Machine Learning on the UCI Heart Disease Data.* Zenodo. [doi:10.5281/zenodo.23841456](https://doi.org/10.5281/zenodo.23841456)

Code, tests and every number below: [github.com/MHKhan50/Heart-Disease](https://github.com/MHKhan50/Heart-Disease) (software [doi:10.5281/zenodo.23833910](https://doi.org/10.5281/zenodo.23833910)).

## Not for clinical use

This model is released so that the paper's results can be checked and reused. It must not be used to diagnose, screen or treat anyone. The data were collected in the 1980s, the label is angiographic narrowing > 50% in patients already referred for angiography, and — the main finding of the paper — **its calibration does not transfer between hospitals** (table below). A probability from this model is not a patient's risk.

## How well does it work?

Leave-one-hospital-out: trained on three hospitals, tested on the fourth (all 13 attributes, duplicates removed). 95% bootstrap intervals in brackets.

| Held-out hospital | n | Disease prevalence | AUROC | Brier | Observed / expected | Calibration slope |
|---|---|---|---|---|---|---|
| Cleveland | 303 | 46% | 0.891 [0.853, 0.925] | 0.150 | 1.39 | 0.95 |
| Hungary | 293 | 36% | 0.904 [0.865, 0.940] | 0.130 | 0.76 | 1.22 |
| Switzerland | 123 | 93% | 0.718 [0.488, 0.937] | 0.155 | 1.36 | 0.60 |
| VA Long Beach | 199 | 74% | 0.717 [0.635, 0.802] | 0.181 | 1.05 | 0.54 |

Pooled 5×5 cross-validation (all hospitals mixed): AUROC 0.904 ± 0.015, Brier 0.122 ± 0.011. The gap between this number and the Switzerland and VA rows is the hospital shift the paper describes. Observed/expected far from 1 means the predicted probabilities are too low (> 1) or too high (< 1) for that hospital.

Out-of-fold AUROC by subgroup: women 0.916 [0.866, 0.955] (n = 193), men 0.882 [0.857, 0.907] (n = 725); age < 50: 0.920, 50–59: 0.898, ≥ 60: 0.837 [0.774, 0.893].

Logistic regression was chosen because it had the best mean AUROC across held-out hospitals; gradient boosting, random forest and TabPFN were not better (see the paper).

## Why not the 99%-accuracy heart model?

The widely shared 1,025-row `heart.csv` holds only 302 unique rows. On a random split, 97.1% of test rows are already in training, which gives AUROC 0.999; with duplicates removed the same pipeline gets 0.909. You can check your own CSV for this in the browser: [Tabular leakage check](https://huggingface.co/spaces/MHkhan50/tabular-leakage-check).

## Inputs

The 13 UCI attributes with their original codes: `age`, `sex` (1 = male), `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`. Pass all values as floats (`.astype(float)`). Missing values are allowed (use `NaN`); the pipeline imputes them and adds missing-value indicators, because missingness differs strongly between hospitals. A cholesterol or blood pressure of 0 means "not measured" and must be passed as `NaN`.

**Chest-pain coding.** The UCI documentation names `cp = 4` "asymptomatic", but [Pattabhi (2026), arXiv:2611.33248](https://arxiv.org/abs/2611.33248) shows the codes are stored in reverse of the documentation, so `cp = 4` marks typical angina. `cp` is one-hot encoded, so predictions do not depend on which reading is right — but do not interpret its coefficients by the documentation's labels.

## Files

| File | What it is |
|---|---|
| `config.json` | feature order, file names, intended use |
| `model.joblib` | scikit-learn pipeline (imputation, scaling, one-hot, logistic regression); scikit-learn 1.6.1 |
| `model.json` | every number of the same pipeline in plain JSON, runnable without scikit-learn; checked to match `model.joblib` to 1e-9 on all 918 records |
| `metrics.csv` | the leave-one-hospital-out table above, from the repository |
| `example.py` | load either file and predict |

## Use

```python
import json, joblib, pandas as pd
from huggingface_hub import hf_hub_download

repo = "MHkhan50/heart-disease-uci-logreg"
cfg = json.load(open(hf_hub_download(repo, "config.json")))
pipe = joblib.load(hf_hub_download(repo, "model.joblib"))
x = pd.DataFrame([dict(age=58, sex=1, cp=3, trestbps=140, chol=211, fbs=0, restecg=2,
                       thalach=165, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3)])[cfg["features"]].astype(float)
print(pipe.predict_proba(x)[:, 1])   # a score for research comparisons, not a patient's risk
```

Only load `joblib` files you trust; `model.json` is the safe alternative.

## Training data and licence

UCI Machine Learning Repository, Heart Disease (Janosi, Steinbrunn, Pfisterer and Detrano, 1989), CC BY 4.0, [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X). Processed files of the four hospitals, 920 records, 2 exact duplicates removed (918). Target: `num > 0`. Model and code: MIT.

## Citation

```bibtex
@misc{hussain2026heart,
  author = {Hussain, Muzammal},
  title  = {{Duplicates, Hospital Shift and Missingness Shortcuts: A Leakage Audit and Leave-One-Hospital-Out Re-evaluation of Machine Learning on the UCI Heart Disease Data}},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.23841456}
}
```
