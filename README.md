# Heart Disease Prediction V2: Leakage Audit and Cross-Hospital Validation

[![tests](https://github.com/MHKhan50/heart-disease/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/heart-disease/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23833910.svg)](https://doi.org/10.5281/zenodo.23833910)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/muzammalhussain11/heart-disease-v2-leakage-audit-hospital-split)

**Status:** V2 experiments complete (October 2026). Results below.

**Paper (preprint)**: *Duplicates, Hospital Shift and Missingness Shortcuts: A Leakage Audit and Leave-One-Hospital-Out Re-evaluation of Machine Learning on the UCI Heart Disease Data*, [doi:10.5281/zenodo.23841456](https://doi.org/10.5281/zenodo.23841456). PDF and LaTeX source in [`paper/`](paper/).

**Hugging Face**: the reference logistic regression with a research-only model card, as `model.joblib` and a plain `model.json` that runs without scikit-learn ([MHkhan50/heart-disease-uci-logreg](https://huggingface.co/MHkhan50/heart-disease-uci-logreg)), and a browser tool that checks any CSV for duplicate leakage before training ([Tabular leakage check](https://huggingface.co/spaces/MHkhan50/tabular-leakage-check)). Built by [`notebooks/heart_hf_release.ipynb`](notebooks/heart_hf_release.ipynb) from [`hf/`](hf/); the release notebook first checks that the pipeline reproduces the leave-one-hospital-out AUROC in `results/`.

A rebuild of my 2022 heart disease project (V1), which compared Random
Forest, XGBoost and a neural network on a merged heart disease dataset and
reported accuracy only. V2 asks a stricter question: how well do these models
hold up when the evaluation is done properly, and when a model trained at some
hospitals is tested at a hospital it has never seen?

## Why V2

V1 had three weaknesses that are common in published work on this data:

1. **Duplicate rows.** Widely shared merged versions of this dataset contain
   many repeated records. When copies land in both the training and test
   split, scores are inflated.
2. **Accuracy only.** Clinical use needs discrimination (AUROC), sensitivity,
   calibration and confidence intervals.
3. **No external validation.** All data was pooled and split at random, so the
   results say nothing about a new hospital.

## Data

UCI Heart Disease databases from four sites: Cleveland Clinic Foundation,
Hungarian Institute of Cardiology (Budapest), V.A. Medical Center (Long Beach)
and University Hospital (Zurich). The 14 standard attributes are used, with
the source hospital kept on every row. See [`data/README.md`](data/README.md).

## Experiments

| # | Experiment | Question |
|---|---|---|
| 1 | Leakage audit | How much do duplicate rows inflate reported scores? |
| 2 | Leave-one-hospital-out | Train on three hospitals, test on the fourth |
| 3 | Model comparison | Logistic regression, Random Forest, XGBoost, LightGBM, CatBoost, TabPFN v2 |
| 4 | Calibration | Can the predicted probabilities be trusted? |
| 5 | Explainability and subgroups | SHAP feature effects; performance by sex and age band |

Missing values (notably `ca` and `thal` at some sites) are imputed inside the
cross-validation folds, with missing-indicator features, rather than dropped.

## Results

918 patients from four hospitals after removing 2 exact duplicates. Six
models, fixed default hyperparameters, preprocessing fitted inside each
training fold. Full tables are in [`results/`](results).

### 1. Duplicate rows make the widely shared file look almost perfect

Random 80/20 splits of the 1,025-row Kaggle file, 20 repeats, Random Forest
([`leakage_audit.csv`](results/leakage_audit.csv)):

| Data | Rows | Test rows already in training | Accuracy | AUROC |
|---|---|---|---|---|
| As shared (with duplicates) | 1,025 | 97.1% | 0.995 ± 0.008 | 0.999 ± 0.002 |
| Duplicates removed | 302 | 0% | 0.833 ± 0.038 | 0.909 ± 0.032 |

Almost every test row has an exact copy in the training set, so near-perfect
scores on this file measure memorisation, not prediction. This also explains
the very high accuracies (including V1's) reported on it.

### 2. Internally, a simple model is as good as the modern ones

Repeated stratified 5-fold CV on the pooled four-hospital data, 5 repeats
([`internal_cv_summary.csv`](results/internal_cv_summary.csv)):

| Model | AUROC | Brier | ECE |
|---|---|---|---|
| TabPFN | 0.907 ± 0.018 | 0.120 | 0.062 |
| Logistic regression | 0.904 ± 0.015 | 0.122 | 0.066 |
| Random Forest | 0.895 ± 0.023 | 0.129 | 0.073 |
| CatBoost | 0.894 ± 0.024 | 0.129 | 0.075 |
| XGBoost | 0.893 ± 0.020 | 0.127 | 0.070 |
| LightGBM | 0.882 ± 0.022 | 0.139 | 0.097 |

The spread between models (0.88 to 0.91) is about the size of the fold-to-fold
variation. TabPFN is marginally best, but logistic regression is essentially
level with it.

### 3. Performance drops at unseen hospitals, and calibration breaks

Leave-one-hospital-out AUROC with 95% bootstrap CI, all 13 attributes
([`loso_auroc_all.csv`](results/loso_auroc_all.csv)):

| Model | Cleveland | Hungary | Switzerland | VA Long Beach |
|---|---|---|---|---|
| Logistic regression | 0.891 [0.853, 0.925] | 0.904 [0.865, 0.940] | 0.718 [0.488, 0.937] | 0.717 [0.635, 0.802] |
| Random Forest | 0.883 [0.842, 0.921] | 0.893 [0.855, 0.931] | 0.727 [0.497, 0.966] | 0.724 [0.642, 0.812] |
| TabPFN | 0.881 [0.838, 0.919] | 0.898 [0.857, 0.936] | 0.700 [0.466, 0.925] | 0.728 [0.650, 0.816] |
| XGBoost | 0.853 [0.809, 0.895] | 0.880 [0.838, 0.918] | 0.714 [0.484, 0.950] | 0.698 [0.612, 0.791] |
| LightGBM | 0.856 [0.813, 0.894] | 0.871 [0.829, 0.914] | 0.710 [0.480, 0.937] | 0.704 [0.615, 0.799] |
| CatBoost | 0.866 [0.821, 0.904] | 0.855 [0.811, 0.897] | 0.698 [0.476, 0.936] | 0.715 [0.629, 0.807] |

![Internal vs external AUROC](results/figures/internal_vs_external.png)

- Cleveland and Hungary transfer well (AUROC 0.85 to 0.90, close to internal CV).
- VA Long Beach drops to about 0.70 to 0.73 for every model, and its upper CI
  bounds (0.79 to 0.82) sit below the internal estimates. Specificity there falls
  to about 0.56 on average.
- Switzerland's estimate is not informative: 115 of its 123 patients have
  disease (93.5%), so its AUROC rests on 8 negatives and the CI spans roughly
  0.47 to 0.97.
- **Calibration does not transfer.** Disease prevalence ranges from 36%
  (Hungary) to 93% (Switzerland). Models over-predict risk in Hungary
  (observed/expected 0.65 to 0.79) and under-predict in Switzerland (1.31 to
  1.48) and VA (1.05 to 1.23); calibration intercepts at Switzerland are
  about +2.4 on the logit scale. A model would need local recalibration
  before use at a new site.

![Calibration on held-out hospitals](results/figures/calibration_loso.png)

### 4. The model partly learns *which hospital* a patient came from

SHAP values for XGBoost on the pooled data:

![SHAP summary](results/figures/shap_summary.png)

The top features include chest-pain code 4 (`cp = 4`, see the note below),
exercise-induced angina, ST depression (`oldpeak`), male sex, a flat ST slope
and the number of major vessels (`ca`). But the *missing-value indicators*
for cholesterol, `ca` and fasting blood sugar also carry weight. Cholesterol
is missing for every Switzerland patient, where 93.5% have disease, so
"cholesterol not recorded" acts as a proxy for the hospital rather than for
the patient's physiology.

Removing the three attributes that are mostly missing outside Cleveland
(`slope`, `ca`, `thal`; [`loso_auroc_core.csv`](results/loso_auroc_core.csv))
lowers AUROC at Cleveland (logistic regression 0.891 to 0.857) but slightly
raises it at Switzerland and VA for most models (e.g. Random Forest at
Switzerland 0.727 to 0.789, TabPFN at VA 0.728 to 0.746). The confidence
intervals overlap, so this is suggestive rather than conclusive.

> **Note on chest-pain coding (December 2026).** The UCI documentation names `cp = 4` "asymptomatic".
> [Pattabhi (2026), arXiv:2611.33248](https://arxiv.org/abs/2611.33248) shows that the chest-pain codes are stored in
> reverse of the documentation at all four sites, so `cp = 4` marks typical angina, and notes that the first version
> of this work did not identify this. Version 1 of the paper and README described `cp = 4` as asymptomatic chest pain;
> that wording is corrected here and in version 2 of the paper. `cp` is one-hot encoded, so no prediction, AUROC,
> calibration or SHAP value changes.

### 5. Subgroups

Out-of-fold AUROC of logistic regression, the model with the best mean
AUROC across held-out hospitals ([`subgroups.csv`](results/subgroups.csv)):
women 0.916 [0.866, 0.955] (n = 193), men 0.882 [0.857, 0.907] (n = 725);
age < 50: 0.920, 50 to 59: 0.898, 60 and over: 0.837 [0.774, 0.893]. Discrimination is
lowest in the oldest group, where disease prevalence is highest (73%).

### Takeaways

1. Check for duplicates before trusting any score on this data.
2. On clean data, logistic regression matches gradient boosting and a tabular
   foundation model internally.
3. Internal CV overstates performance at a new hospital, and probabilities
   need recalibration per site.
4. Missingness patterns can let a model identify the site; this should be
   checked whenever data are pooled from several sources.

### Control: leave-one-hospital-out without missing-value indicators

Run with `notebooks/heart_loso_no_indicators_cpu.ipynb` (results in `results/loso_no_indicators/`). Removing the
indicators changed out-of-hospital AUROC by at most 0.016 at Cleveland, Hungary and VA Long Beach (mean change
-0.010, -0.001 and -0.005 over the five classical models) and worsened calibration in 11 of 15 model-site pairs.
The indicators carry hospital information that the models use, but they are not what makes VA Long Beach hard.

| Held-out site | Mean AUROC change | Range over models |
|---|---|---|
| Cleveland | -0.010 | -0.016 to -0.004 |
| Hungary | -0.001 | -0.012 to +0.010 |
| Switzerland (8 negatives, not interpreted) | -0.007 | -0.041 to +0.027 |
| VA Long Beach | -0.005 | -0.014 to +0.007 |

## Run it

**On Kaggle (recommended):** copy the [published notebook](https://www.kaggle.com/code/muzammalhussain11/heart-disease-v2-leakage-audit-hospital-split)
(or import [`notebooks/heart_disease_v2.ipynb`](notebooks/heart_disease_v2.ipynb)), set Accelerator = None and Internet = On, add the dataset
`johnsmith88/heart-disease-dataset` (used only for the leakage audit), then
*Save & Run All*. CPU is enough.

**Locally:**

```bash
pip install -e ".[models,dev]"
python scripts/run_all.py --out results            # downloads the UCI files
python scripts/run_all.py --out results --quick    # fast smoke run
pytest                                             # offline tests on synthetic data
```

Outputs: `site_summary.csv`, `leakage_audit.csv`, `internal_cv_summary.csv`,
`loso_auroc_all.csv`, `loso_auroc_core.csv`, `loso_all_metrics.csv`,
`subgroups.csv` and figures (internal vs external AUROC, calibration on
held-out hospitals, SHAP).

## Repository structure

```
src/heartv2/   package: data loading, models, evaluation, plots
notebooks/     Kaggle notebook
scripts/       run_all.py (all experiments from the command line)
tests/         offline tests using synthetic data in the UCI file format
results/       tables and figures
data/          data instructions (data itself is not committed)
```

## Limitations

- **Small, old data.** 918 patients from four hospitals, collected for the 1989 study by Detrano et al., with only
  the 14 standard attributes; many factors used in current risk scores are not available.
- **Switzerland is not informative on its own.** 115 of its 123 patients have disease, so its AUROC rests on 8
  negatives and the interval spans roughly 0.47 to 0.97.
- **Missingness tracks the hospital.** Missing-value indicators (cholesterol at Switzerland, `ca` and `thal` outside
  Cleveland) act partly as a proxy for the site; removing those attributes changes AUROC within overlapping
  intervals, so the effect is suggestive rather than conclusive.
- **Fixed default hyperparameters** for all six models; no tuning search.
- **Calibration needs local refitting** at a new site; the probabilities from pooled training do not transfer.
- Research code only. Not a medical device and not for diagnosis.

## Disclaimer

Research code only. Not a medical device and not for diagnosis.

## Citation

```bibtex
@misc{hussain2026heart,
  author    = {Hussain, Muzammal},
  title     = {{Duplicates, Hospital Shift and Missingness Shortcuts: A Leakage Audit and Leave-One-Hospital-Out Re-evaluation of Machine Learning on the UCI Heart Disease Data}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23841456},
  url       = {https://doi.org/10.5281/zenodo.23841456}
}
```

Software (code, notebooks, results): [doi:10.5281/zenodo.23833910](https://doi.org/10.5281/zenodo.23833910).

Hussain, M. (2026). *Heart Disease Prediction V2: Leakage Audit and Leave-One-Hospital-Out Validation* (v2.1.0). Zenodo. https://doi.org/10.5281/zenodo.23833910

See also [`CITATION.cff`](CITATION.cff). Please also cite the original data source:
Detrano R, Janosi A, Steinbrunn W, Pfisterer M, et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology* 64(5):304-310, 1989.

## License

[MIT](LICENSE) © 2026 Muzammal Hussain

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
