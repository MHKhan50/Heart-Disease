import numpy as np
import pandas as pd

from heartv2.models import make_preprocessor
from heartv2.plots import readable_name


def test_indicators_can_be_dropped():
    df = pd.DataFrame({"age": [50, 60, 70, 55], "chol": [200, np.nan, 250, np.nan], "sex": [1, 0, 1, 0],
                       "cp": [1, 2, 4, 4]})
    with_ind = make_preprocessor(list(df.columns)).fit(df).get_feature_names_out()
    without = make_preprocessor(list(df.columns), indicators=False).fit(df).get_feature_names_out()
    assert any("missingindicator" in c for c in with_ind) and not any("missingindicator" in c for c in without)


def test_readable_names():
    assert readable_name("num__missingindicator_chol") == "cholesterol missing"
    assert readable_name("cat__cp_4.0") == "chest-pain code 4"
