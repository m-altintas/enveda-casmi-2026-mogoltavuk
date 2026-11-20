import numpy as np
import pandas as pd

from casmi.ranker import FEATURES, add_features, subsample


def _table():
    return pd.DataFrame(
        {
            "molecule_id": ["a", "a", "a", "b"],
            "cos": [0.9, np.nan, 0.3, np.nan],
            "lsid": [1.0, 5.0, 0.0, 2.0],
            "lpmid": [0.0, 1.0, 0.0, 0.0],
            "pop": [1.0, 6.0, 0.0, 2.0],
            "hit": [False, True, False, True],
        }
    )


def test_add_features_relative_columns():
    t = add_features(_table())
    assert set(FEATURES) <= set(t.columns)
    a = t[t.molecule_id == "a"]
    assert a["pop_gap"].tolist() == [-5.0, 0.0, -6.0]
    assert a["pop_rank"].tolist() == [2.0, 1.0, 3.0]
    assert np.allclose(a["cos_gap"], [0.0, -1.9, -0.6])
    assert a["n_lib"].tolist() == [2.0] * 3 and a["max_cos"].iloc[0] == 0.9
    assert t["tani"].isna().all()
    assert "has_lib" not in _table()  # input untouched
    assert t["abs_mass_err"].isna().all() and t["np_lotus"].isna().all()


def test_np_flags_and_mass_error():
    t = add_features(_table().assign(np=[3, -1, 4, 0], mass_err_ppm=[-2.0, 1.0, np.nan, 0.5]))
    assert t["np_coconut"].tolist()[:1] == [1.0] and np.isnan(t["np_coconut"].iloc[1])
    assert t["np_npatlas"].tolist()[2] == 1.0 and t["np_lotus"].tolist()[3] == 0.0
    assert t["abs_mass_err"].tolist()[0] == 2.0


def test_subsample_keeps_answers_and_library_rows():
    t = add_features(_table())
    s = subsample(t, top=1)
    assert s["hit"].sum() == 2 and (s["has_lib"] > 0).sum() == 2


def test_subsample_adds_random_tail_rows():
    t = add_features(pd.DataFrame({"molecule_id": ["a"] * 50, "cos": np.nan, "lsid": np.arange(50.0),
                                   "lpmid": 0.0, "pop": np.arange(50.0), "hit": [True] + [False] * 49}))
    s = subsample(t, top=5, n_random=10)
    assert 10 <= len(s) <= 16 and s["hit"].any()  # random rows may overlap the top-5 and the answer
    assert (s["pop_rank"] > 5).sum() >= 5


def test_select_features_drops_missing_spectral_scores():
    import pandas as pd

    from casmi.ranker import FEATURES, add_features, select_features

    t = add_features(pd.DataFrame({"molecule_id": ["a", "a"], "cos": [0.5, None], "pop": [1.0, 2.0],
                                   "lsid": [1.0, 2.0], "lpmid": [0.0, 1.0], "tani": [0.2, 0.3]}))
    feats = select_features(t)
    assert "tani_rank" in feats and "emb" not in feats and "emb_gap" not in feats
    assert set(feats) <= set(FEATURES)


def test_select_features_keeps_analog_features_only_when_present():
    from casmi.ranker import select_features

    base = {"molecule_id": ["a", "a"], "cos": [0.5, None], "pop": [1.0, 2.0], "lsid": [1.0, 2.0], "lpmid": [0.0, 1.0]}
    without = select_features(add_features(pd.DataFrame(base)))
    assert not any(f.startswith("ana_") for f in without)
    t = add_features(pd.DataFrame({**base, "ana_max": [0.4, 0.9], "ana_w": [0.2, 0.5], "ana_cos": [0.7, 0.7]}))
    feats = select_features(t)
    assert {"ana_max", "ana_w", "ana_cos", "ana_w_rank"} <= set(feats)
    assert t.loc[1, "ana_w_rank"] == 1.0 and t.loc[0, "ana_max_gap"] < 0
