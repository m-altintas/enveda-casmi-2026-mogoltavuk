import numpy as np
import pandas as pd

from casmi.layout import pool_first, pool_mask


def _order(mol, score, new):
    d = pd.DataFrame({"m": mol, "i": np.arange(len(mol)), "s": new})
    return {m: g.sort_values("s", ascending=False)["i"].tolist() for m, g in d.groupby("m")}


def test_pubchem_rows_take_the_slots():
    mol = np.array(["A"] * 6)
    score = np.array([9, 8, 7, 6, 5, 4], float)
    pool = np.array([False, False, True, True, True, True])
    new = pool_first(mol, score, pool, slots=(2, 4))
    assert _order(mol, score, new)["A"] == [2, 0, 3, 1, 4, 5]


def test_runs_out_of_pool():
    mol = np.array(["A"] * 4)
    pool = np.array([True, False, False, False])
    new = pool_first(mol, np.array([1.0, 5.0, 4.0, 3.0]), pool, slots=(2,))
    assert _order(mol, None, new)["A"] == [0, 1, 2, 3]


def test_molecules_independent_and_no_slots_is_strict():
    mol = np.array(["A", "A", "B", "B"])
    pool = np.array([False, True, True, False])
    new = pool_first(mol, np.array([2.0, 1.0, 1.0, 2.0]), pool, slots=())
    o = _order(mol, None, new)
    assert o["A"] == [1, 0] and o["B"] == [2, 3]


def test_pool_mask():
    m = pool_mask(pd.Series(["k", None, None, None]), pd.Series([0, 1, 2, np.nan]))
    assert m.tolist() == [True, True, False, False]
