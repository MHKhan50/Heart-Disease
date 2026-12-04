import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from heartv2.data import FEATURES_ALL, FEATURES_CORE, drop_duplicates, load_uci
from heartv2.export import export_pipeline, predict_proba_json
from heartv2.models import make_pipeline


def test_json_matches_sklearn(uci_dir, tmp_path):
    df, _ = drop_duplicates(load_uci(uci_dir))
    for feats in (FEATURES_ALL, FEATURES_CORE):
        pipe = make_pipeline(lambda: LogisticRegression(max_iter=5000), feats).fit(df[feats], df["target"])
        path = tmp_path / "m.json"
        assert export_pipeline(pipe, df[feats], path) < 1e-9
        spec = json.loads(path.read_text())
        assert len(spec["coef"]) == len(spec["feature_names"])
        # Unseen category and all-missing rows still give the same answer as sklearn.
        odd = df[feats].head(5).copy()
        odd["cp"] = 9
        odd.iloc[0] = np.nan
        assert np.allclose(predict_proba_json(spec, odd), pipe.predict_proba(odd)[:, 1], atol=1e-9)
