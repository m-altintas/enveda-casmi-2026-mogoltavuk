import pandas as pd
import pytest

from casmi.submission import fill_by_mass, to_frame


def test_fill_by_mass_tops_up_short_lists_without_duplicates():
    pool = pd.DataFrame({"smiles": ["a", "b", "c", "d"], "mass": [100.0, 100.4, 99.0, 300.0]})
    ranked = {"m1": ["b"], "m2": []}
    masses = {"m1": 100.0, "m2": 299.0}
    out = fill_by_mass(ranked, masses, pool, max_rank=3)
    assert out["m1"] == ["b", "a", "c"]
    assert out["m2"][0] == "d"


def test_to_frame_matches_the_required_format():
    frame = to_frame({"m2": ["CCO", "CCC"], "m1": ["C"]}, ["m1", "m2"])
    assert frame.columns.tolist() == ["molecule_id", "smiles"]
    assert frame["smiles"].tolist() == ["C", "CCO;CCC"]


def test_to_frame_rejects_missing_or_empty_molecules():
    with pytest.raises(ValueError):
        to_frame({"m1": []}, ["m1"])
    with pytest.raises(ValueError):
        to_frame({}, ["m1"])
