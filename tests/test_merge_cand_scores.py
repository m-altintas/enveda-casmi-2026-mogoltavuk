"""Second spectrum model: merged score files and optional ranker features."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_cand_scores import merge  # noqa: E402

from casmi.ranker import FEATURES, select_features  # noqa: E402


def _scores(v: float) -> pd.DataFrame:
    return pd.DataFrame({"molecule": ["m1", "m1", "m2"], "ik14": ["A", "B", "A"], "tani": v, "emb": v})


def test_merge_renames_second_model() -> None:
    m = merge(_scores(0.1), _scores(0.9))
    assert list(m.columns) == ["molecule", "ik14", "tani", "emb", "tani2", "emb2"]
    assert (m["tani"] == 0.1).all() and (m["emb2"] == 0.9).all()


def test_merge_rejects_mismatched_candidates() -> None:
    with pytest.raises(ValueError):
        merge(_scores(0.1), _scores(0.9).iloc[:2])


def test_second_model_features_dropped_when_absent() -> None:
    t = pd.DataFrame({f: [0.0] for f in FEATURES}).assign(tani2=float("nan"), emb2=float("nan"))
    feats = select_features(t)
    assert not any(f.startswith(("tani2", "emb2")) for f in feats)
    assert "tani_gap" in feats and feats == [f for f in FEATURES if not f.startswith(("tani2", "emb2"))]
