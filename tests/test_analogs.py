import numpy as np
from scipy import sparse

from casmi.analogs import analog_scores, dense_top, molecule_analogs, top_analogs


def _rows(*vecs):
    x = sparse.csr_matrix(np.array(vecs, dtype=np.float32))
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return sparse.csr_matrix(sparse.diags(1.0 / norms) @ x)


def test_top_analogs_finds_best_references_across_chunks():
    q = _rows([1, 0, 0], [0, 1, 0])
    ref = _rows([0, 1, 0], [1, 0.1, 0], [0, 0, 1], [1, 0, 0])
    idx, cos = top_analogs(q, ref, k=2, chunk=3)
    assert idx.shape == (2, 2)
    assert idx[0, 0] == 3 and np.isclose(cos[0, 0], 1.0)
    assert idx[0, 1] == 1
    assert idx[1, 0] == 0
    assert (np.diff(cos, axis=1) <= 1e-6).all()


def test_top_analogs_pads_when_fewer_references_than_k():
    idx, cos = top_analogs(_rows([1, 0]), _rows([1, 0]), k=3, chunk=10)
    assert idx[0, 0] == 0 and (idx[0, 1:] == -1).all() and (cos[0, 1:] == 0).all()


def test_molecule_analogs_keeps_best_cosine_per_structure():
    mol = np.array(["a", "a", "b"])
    ref_key = np.array(["x", "y", "z"])
    idx = np.array([[0, 1], [0, 2], [2, -1]])
    cos = np.array([[0.9, 0.5], [0.95, 0.4], [0.7, 0.0]], dtype=np.float32)
    out = molecule_analogs(mol, idx, cos, ref_key, n=2)
    a = out[out["molecule_id"] == "a"].set_index("key")["cos"]
    assert list(a.index) == ["x", "y"] and np.isclose(a["x"], 0.95)
    assert list(out[out["molecule_id"] == "b"]["key"]) == ["z"]


def test_analog_scores_max_and_weighted_tanimoto():
    cand = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
    analogs = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.uint8)
    w = np.array([1.0, 0.5], dtype=np.float32)
    tmax, tw = analog_scores(cand, analogs, w)
    assert np.isclose(tmax[0], 1.0)
    assert np.isclose(tmax[1], 1 / 3)
    expected0 = (1.0 * 1.0 + 0.5 ** 4 * (1 / 3)) / (1.0 + 0.5 ** 4)
    assert np.isclose(tw[0], expected0, atol=1e-6)


def test_analog_scores_without_analogs_are_nan():
    tmax, tw = analog_scores(np.ones((2, 4), dtype=np.uint8), np.zeros((0, 4), dtype=np.uint8), np.zeros(0))
    assert np.isnan(tmax).all() and np.isnan(tw).all()


def test_analog_table_searches_within_mode_and_keeps_best_structures():
    from casmi.analogs import analog_table

    mz = np.array([[100.0, 200.0], [100.0, 200.0], [100.0, 300.0], [100.0, 200.0]], dtype=np.float32)
    inten = np.ones_like(mz)
    ana = analog_table(np.array(["m"]), np.array(["pos"]), mz[:1], inten[:1],
                       np.array(["a", "b", "c"]), np.array(["pos", "pos", "neg"]), mz[1:], inten[1:], k=5, n=5)
    assert set(ana["key"]) == {"a", "b"}
    assert ana.iloc[0]["key"] == "a" and np.isclose(ana.iloc[0]["cos"], 1.0)


def test_candidate_features_match_analog_scores_and_skip_unknown_molecules():
    from casmi.analogs import candidate_features

    cand = np.packbits(np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]], dtype=np.uint8), axis=1)
    ana = __import__("pandas").DataFrame({"molecule_id": ["m", "m"], "key": ["x", "zz"], "cos": [0.8, 0.9]})
    fps = {"x": np.packbits(np.array([1, 1, 0, 0], dtype=np.uint8))}
    out = candidate_features(np.array(["m", "m", "q"]), cand, ana, fps, n_bits=4)
    assert np.isclose(out["ana_max"][0], 1.0) and np.isclose(out["ana_max"][1], 0.0)
    assert np.isclose(out["ana_cos"][0], 0.8)
    assert out.iloc[2].isna().all()


def test_dense_top_normalises_and_crosses_chunks():
    q = np.array([[2, 0, 0], [0, 3, 0]], np.float16)
    ref = np.array([[0, 1, 0], [1, 0.1, 0], [0, 0, 1], [5, 0, 0]], np.float16)
    idx, cos = dense_top(q, ref, k=2, chunk=3, q_chunk=1)
    assert idx[0, 0] == 3 and np.isclose(cos[0, 0], 1.0, atol=1e-3)
    assert idx[0, 1] == 1
    assert idx[1, 0] == 0
    assert (np.diff(cos, axis=1) <= 1e-6).all()


def test_dense_top_skips_non_finite_rows():
    q = np.array([[1, 0], [np.nan, np.nan]], np.float32)
    ref = np.array([[np.nan, np.nan], [1, 0]], np.float32)
    idx, cos = dense_top(q, ref, k=2, chunk=10)
    assert idx[0, 0] == 1 and idx[0, 1] == -1
    assert (idx[1] == -1).all() and (cos[1] == 0).all()
