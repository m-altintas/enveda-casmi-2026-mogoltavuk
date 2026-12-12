"""_c2p_pick / _c2p_lists: PubMed gap and neural margin thresholds, key checks, cap order, scope and guards."""
import collections
import importlib.util
import math
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parents[1] / "scripts" / "build_prior_arm.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def _z(L, d):
    a = np.array([d.get(s, math.nan) for s in L], dtype=float)
    ok = np.isfinite(a)
    mu, sd = a[ok].mean(), a[ok].std()
    return {s: ((v - mu) / sd if o else math.nan) for s, v, o in zip(L, a, ok)}


ns = {"__name__": "c2p_test", "_c2c": collections, "_c2m": math, "_c2_z": _z, "_C2_BAD": frozenset(("", "C")),
      "_C2_LAMS_A": (0.48, 0.22, 0.16, 0.14), "_C2_NEURAL": ("_v10_out", "_v9_out", "_cp_out", "_v11_out")}
ns["_c2c"] = collections
exec(b.cell("blind", 2), ns)
pick, lists = ns["_c2p_pick"], ns["_c2p_lists"]
key = lambda s: s.upper()                                    # noqa: E731


def test_gap_and_margin():
    rows = [("m", ["a", "b", "c"], {"a": 1.0, "b": 0.5, "c": -1.0})]
    lp = {"a": 1.0, "b": 3.5, "c": 9.0}.get
    p, st = pick(rows, lp, key, 2.0, 1.0, 10)
    assert [x["chal"] for x in p] == ["b"]                  # c has the larger gap but fails the margin
    p, _ = pick(rows, lp, key, 2.0, 3.0, 10)
    assert p[0]["chal"] == "c"
    p, st = pick(rows, {"a": 1.0, "b": 2.9, "c": 2.0}.get, key, 2.0, 3.0, 10)
    assert not p and st["no_pick"] == 1


def test_same_key_skipped_and_cap_order():
    same_key = [("m1", ["a", "A"], {"a": 0.0, "A": 0.0})]
    assert not pick(same_key, {"a": 0.0, "A": 5.0}.get, key, 2.0, 1.0, 10)[0]
    rows = [(m, ["l" + m, "c" + m], {"l" + m: 0.0, "c" + m: 0.0}) for m in "xyz"]
    gaps = {"cx": 2.5, "cy": 4.0, "cz": 3.0}
    p, st = pick(rows, lambda s: gaps.get(s, 0.0), key, 2.0, 1.0, 2)
    assert [x["mid"] for x in p] == ["y", "z"] and st["candidates"] == 3 and st["picked"] == 2


def test_lists_scope_guard_formula():
    S = {n: {"m1": {"a": 1, "b": 0.9, "x": 0.1}, "m2": {"a": 1, "b": 0}, "m3": {"a": 1, "b": 0}}
         for n in ns["_C2_NEURAL"]}
    S["_ice_out"] = {"m2": {"a": 0.3}}
    final = {"m1": ["a", "x", "b"], "m2": ["a", "b"], "m3": ["a", "b"], "m4": ["a", "b"]}
    formula = lambda s: "F2" if s == "x" else "F1"          # noqa: E731
    rows, st = lists(final, S, {"m3": 0.9}, 0.8, formula, key, "blind", 10, {"m4"})
    assert [r[0] for r in rows] == ["m1"] and rows[0][1] == ["a", "b"]
    assert st["ice_covered"] == 1 and st["lib_guarded"] == 1 and st["c2a_swapped"] == 1
    rows, _ = lists(final, S, {}, None, formula, key, "all", 10, set())
    assert sorted(r[0] for r in rows) == ["m1", "m2", "m3"]  # m4 has no neural scores
