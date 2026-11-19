import pytest
import numpy as np
import pandas as pd

from casmi.library_search import LibrarySearch

# Two isomers share mass 100.0; a third structure is far away in mass.
REF = pd.DataFrame(
    {
        "ik14c": ["ISO1", "ISO1", "ISO2", "FAR"],
        "smiles": ["s_iso1", "s_iso1", "s_iso2", "s_far"],
        "mass": [100.0, 100.0, 100.0, 300.0],
        "ionization_mode": ["positive", "negative", "positive", "positive"],
    }
)
REF_MZ = np.array([[50.0, 60.0], [40.0, 45.0], [70.0, 80.0], [50.0, 60.0]], dtype=np.float32)
REF_INT = np.ones_like(REF_MZ)


def _search(**kwargs):
    return LibrarySearch(REF, REF_MZ, REF_INT, **kwargs)


def _queries(mz_rows, masses, modes, mols):
    q = pd.DataFrame({"molecule_id": mols, "mass": masses, "ionization_mode": modes})
    mz = np.array(mz_rows, dtype=np.float32)
    return q, mz, np.ones_like(mz)


def test_ranks_mass_matched_candidates_by_cosine():
    q, mz, it = _queries([[70.0, 80.0]], [100.0005], ["positive"], ["m1"])
    ranked = _search(ppm=10).rank(q, mz, it)
    assert ranked == {"m1": ["s_iso2", "s_iso1"]}  # FAR filtered by mass


def test_only_same_ionization_mode_spectra_are_compared():
    # Matches ISO1's negative spectrum, but the query is positive: ISO1 scores only via its
    # positive spectrum, which shares nothing, so the tie keeps both candidates.
    q, mz, it = _queries([[40.0, 45.0]], [100.0], ["positive"], ["m1"])
    ranked = _search(ppm=10).rank(q, mz, it)
    assert set(ranked["m1"]) == {"s_iso1", "s_iso2"}


def test_evidence_is_aggregated_over_a_molecules_spectra():
    q, mz, it = _queries([[1.0, 2.0], [50.0, 60.0]], [100.0, 100.0], ["positive", "positive"], ["m1", "m1"])
    assert _search(ppm=10).rank(q, mz, it)["m1"][0] == "s_iso1"


def test_no_candidates_gives_empty_list_and_excluded_structures_are_dropped():
    q, mz, it = _queries([[50.0, 60.0]], [500.0], ["positive"], ["m1"])
    assert _search(ppm=10).rank(q, mz, it) == {"m1": []}
    q, mz, it = _queries([[50.0, 60.0]], [100.0], ["positive"], ["m1"])
    assert _search(ppm=10, exclude=frozenset({"ISO1"})).rank(q, mz, it) == {"m1": ["s_iso2"]}


def test_at_most_max_rank_candidates():
    many = pd.DataFrame(
        {"ik14c": [f"K{i}" for i in range(30)], "smiles": [f"s{i}" for i in range(30)],
         "mass": [100.0] * 30, "ionization_mode": ["positive"] * 30}
    )
    mz = np.tile(np.array([[50.0, 60.0]], dtype=np.float32), (30, 1))
    search = LibrarySearch(many, mz, np.ones_like(mz))
    q, qmz, qit = _queries([[50.0, 60.0]], [100.0], ["positive"], ["m1"])
    assert len(search.rank(q, qmz, qit)["m1"]) == 25


def test_score_table_keeps_every_candidate_with_its_cosine():
    q, mz, it = _queries([[70.0, 80.0], [50.0, 60.0]], [100.0, 300.0], ["positive"] * 2, ["m1", "m2"])
    t = _search(ppm=10).score_table(q, mz, it)
    assert list(t.columns) == ["molecule_id", "ik14c", "smiles", "cos"]
    m1 = t[t.molecule_id == "m1"].set_index("ik14c")["cos"]
    assert m1["ISO2"] == pytest.approx(1.0, abs=1e-5) and m1["ISO1"] == 0.0
    assert t[t.molecule_id == "m2"]["ik14c"].tolist() == ["FAR"]
