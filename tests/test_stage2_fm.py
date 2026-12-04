"""stage2_fm: the fixed-fusion baseline matches the frozen cell's gl_fuse.rerank_multi order."""

import sys

import numpy as np
import pytest

from casmi.data import ROOT
from casmi.stage2_fm import FEATURES, fixed_fusion, group_features

GL_PKG = ROOT / "ref" / "datasets" / "casmi26-glacier"


@pytest.fixture(scope="module")
def gl_fuse():
    if not (GL_PKG / "gl_fuse.py").exists():
        pytest.skip("casmi26-glacier package not downloaded")
    sys.path.insert(0, str(GL_PKG))
    import gl_fuse as mod
    return mod


def _random_group(rng: np.random.Generator):
    n = int(rng.integers(2, 8))
    pos = sorted(rng.choice(np.arange(1, 26), n, replace=False).tolist())
    scores = {m: [None if rng.random() < 0.25 else float(rng.random()) for _ in range(n)] for m in ("ice", "gl")}
    return pos, scores


def test_fixed_fusion_matches_rerank_multi(gl_fuse):
    rng = np.random.default_rng(0)
    for _ in range(300):
        pos, sc = _random_group(rng)
        smis = [f"C{i}" for i in range(25)]
        formulas = [f"F{i}" for i in range(25)]
        for p in pos:
            formulas[p - 1] = "G"
        dicts = [{smis[p - 1]: v for p, v in zip(pos, sc[m])} for m in ("ice", "gl")]
        order = gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(25)], formulas, dicts, [0.5, 0.5],
                                     top_n=25, min_covered=2, tie_eps=0)
        expect = [order[p - 1] + 1 for p in pos]
        fused = fixed_fusion(pos, sc)
        got = [pos[k] for k in sorted(range(len(pos)), key=lambda k: (-fused[k], k))]
        assert got == expect


def test_group_features_shape_and_lead():
    pos, sc = [1, 4, 9], {"ice": [0.2, None, 0.5], "gl": [0.1, 0.3, 0.2]}
    X = group_features(pos, sc)
    assert X.shape == (3, len(FEATURES))
    assert X[0, FEATURES.index("gl_vs_lead")] == 0.0
    assert X[1, FEATURES.index("ice_cov")] == 0.0
    assert X[2, FEATURES.index("ice_rk")] == 1.0
