import numpy as np
import pandas as pd

from casmi.overlay import apply, reorder_groups


def test_group_keeps_its_slots_and_other_rows_stay():
    f = ["A", "B", "A", "C", "A"]
    s = np.array([[0.0], [9.0], [1.0], [9.0], [5.0]])
    order = reorder_groups(f, s, w=10.0)
    assert order[1] == 1 and order[3] == 3
    assert sorted(order[i] for i in (0, 2, 4)) == [0, 2, 4]
    assert order[0] == 4  # strongest score wins the group's first slot at a large weight


def test_zero_weight_keeps_order():
    f = ["A", "A", "A"]
    s = np.array([[3.0], [2.0], [1.0]])
    assert reorder_groups(f, s, w=0.0) == [0, 1, 2]


def test_missing_score_or_unknown_formula_keeps_group():
    s = np.array([[0.0], [np.nan], [5.0]])
    assert reorder_groups(["A", "A", "A"], s, w=10.0) == [0, 1, 2]
    assert reorder_groups(["", "", ""], np.array([[0.0], [1.0], [5.0]]), w=10.0) == [0, 1, 2]


def test_lock_first():
    s = np.array([[0.0], [1.0], [5.0]])
    order = reorder_groups(["A", "A", "A"], s, w=10.0, lock_first=True)
    assert order[0] == 0 and order[1:] == [2, 1]


def test_apply_reorders_top_only():
    sub = pd.DataFrame({"molecule_id": ["m"], "smiles": ["a;b;c;d"]})
    t = pd.DataFrame({"molecule_id": ["m"] * 3, "smiles": ["a", "b", "c"], "pos": [0, 1, 2],
                      "formula": ["X", "X", "Y"]})
    out, audit = apply(sub, np.array([[0.0], [5.0], [1.0]]), t, w=10.0, top_n=3)
    assert out.smiles[0] == "b;a;c;d"
    assert audit["changed"] == 1 and audit["rank1_changed"] == 1
