"""Leave-one-hospital-out with and without missing-value indicators (control for the hospital shortcut), and the
SHAP figure redrawn with readable feature names.

  python scripts/loso_no_indicators.py --out results/loso_no_indicators
"""
import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from heartv2 import plots
from heartv2.data import FEATURES_ALL, drop_duplicates, load_uci
from heartv2.evaluate import leave_one_site_out
from heartv2.models import get_models


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/loso_no_indicators")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="", help="comma-separated subset; empty = all that import")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, n_dup = drop_duplicates(load_uci())
    models = get_models(a.seed, include=a.models.split(",") if a.models else None)
    models.pop("TabPFN", None)  # same comparison for the five classical models; TabPFN needs no indicators
    frames = []
    for ind in (True, False):
        res, _ = leave_one_site_out(df, models, FEATURES_ALL, n_boot=a.n_boot, seed=a.seed, indicators=ind)
        frames.append(res.assign(indicators=ind))
    res = pd.concat(frames)
    res.to_csv(out / "loso_with_without_indicators.csv", index=False)
    cols = [c for c in ("auroc", "auroc_lo", "auroc_hi", "brier", "ece") if c in res]
    wide = res.pivot_table(index=["held_out", "model"], columns="indicators", values=cols)
    wide.columns = [f"{m}_{'with' if i else 'without'}" for m, i in wide.columns]
    wide["auroc_change"] = wide["auroc_without"] - wide["auroc_with"]
    wide.round(3).to_csv(out / "loso_indicator_effect.csv")
    summary = wide.groupby(level="held_out")["auroc_change"].agg(["mean", "min", "max"]).round(3)
    summary.to_csv(out / "auroc_change_by_site.csv")
    print(summary)
    tree = next(m for m in ("XGBoost", "LightGBM", "RandomForest") if m in models)
    plots.shap_summary(df, models[tree], FEATURES_ALL, path=out / "shap_summary.png", seed=a.seed)
    json.dump({"patients": int(len(df)), "duplicates_removed": int(n_dup), "models": list(models), "shap_model": tree},
              open(out / "run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
