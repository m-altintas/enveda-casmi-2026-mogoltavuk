"""_c2x_pick: skips lists c2a swapped, needs the leader unchanged and enough neon17 agreement, stops at the cap."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parents[1] / "scripts" / "build_c2x_arm.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
ns = {"__name__": "c2x_test"}
exec(b.C2X_CELL, ns)
pick = ns["_c2x_pick"]


def row(mid):
    return {"mid": mid, "lead": "L", "chal": "C", "metric": 1.0}


def neon(n_models, n_agree, mids):
    return {f"m{k}": {m: {"C": 1.0 if k < n_agree else 0.0, "L": 0.5} for m in mids} for k in range(n_models)}


def test_skips_done_and_caps():
    mids = ["a", "b", "c", "d"]
    final = {m: ["L", "x", "C"] for m in mids}
    picks, st = pick([row(m) for m in mids], {"a"}, neon(8, 8, mids), final, 2, 6, 6)
    assert [p[0]["mid"] for p in picks] == ["b", "c"]
    assert st["already_swapped"] == 1 and st["picked"] == 2


def test_agreement_threshold():
    final = {"a": ["L", "C"]}
    assert pick([row("a")], set(), neon(8, 5, ["a"]), final, 10, 6, 6)[1]["disagree"] == 1
    assert len(pick([row("a")], set(), neon(8, 6, ["a"]), final, 10, 6, 6)[0]) == 1


def test_min_models_and_missing():
    final = {"a": ["L", "C"], "b": ["L", "C"]}
    p, st = pick([row("a"), row("b")], set(), neon(5, 5, ["a"]), final, 10, 4, 6)
    assert not p and st["too_few_models"] == 1 and st["no_neon"] == 1


def test_leader_moved():
    p, st = pick([row("a")], set(), neon(8, 8, ["a"]), {"a": ["C", "L"]}, 10, 6, 6)
    assert not p and st["leader_moved"] == 1
