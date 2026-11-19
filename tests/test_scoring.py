import pytest

from casmi.scoring import ik14_of, mrr, official_mrr, reciprocal_ranks

TRUTH = {
    "m_a": "CC(=O)O",  # acetic acid
    "m_b": "C[C@H](N)C(=O)O",  # L-alanine
    "m_c": "OC1=CC=CC=C1",  # phenol
    "m_d": "CC(=O)C",  # acetone (keto)
}


def test_ik14_ignores_stereo_and_tautomer():
    assert ik14_of("C[C@H](N)C(=O)O") == ik14_of("C[C@@H](N)C(=O)O")
    assert ik14_of("CC(=O)C") == ik14_of("CC(O)=C")  # keto / enol
    assert ik14_of("not a molecule") is None


def test_reciprocal_ranks_cover_hit_miss_and_equivalent_forms():
    ranked = {
        "m_a": ["CC(=O)O", "CCO"],  # rank 1
        "m_b": ["CCO", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O"],  # enantiomer at rank 2
        "m_c": ["CCO"],  # miss
        "m_d": ["CCO", "CCC", "CCCC", "CC(O)=C"],  # enol form at rank 4
    }
    rr = reciprocal_ranks(ranked, TRUTH)
    assert rr.to_dict() == {"m_a": 1.0, "m_b": 0.5, "m_c": 0.0, "m_d": 0.25}
    assert mrr(ranked, TRUTH) == pytest.approx(0.4375)


def test_missing_molecule_scores_zero():
    assert reciprocal_ranks({}, {"m_a": "CCO"}).to_dict() == {"m_a": 0.0}


def test_too_many_guesses_is_rejected_like_the_leaderboard():
    with pytest.raises(ValueError):
        reciprocal_ranks({"m_a": ["CCO"] * 26}, {"m_a": "CCO"})


def test_fast_path_matches_official_metric():
    ranked = {
        "m_a": ["CCO", "CC(=O)O"],
        "m_b": ["CC(N)C(=O)O"],
        "m_c": ["c1ccccc1", "Oc1ccccc1"],
        "m_d": ["CCC"],
    }
    assert mrr(ranked, TRUTH) == pytest.approx(official_mrr(ranked, TRUTH))


def test_guesses_are_cleaned_like_the_official_metric():
    ranked = {"m_a": ["", " CCO ", "CC(=O)O"], "m_c": ["  ", "Oc1ccccc1"]}
    truth = {"m_a": "CC(=O)O", "m_c": "OC1=CC=CC=C1"}
    assert reciprocal_ranks(ranked, truth).to_dict() == {"m_a": 0.5, "m_c": 1.0}
    assert mrr(ranked, truth) == pytest.approx(official_mrr(ranked, truth))


def test_comma_separated_truth_accepts_any_answer():
    assert reciprocal_ranks({"m": ["CCC", "CCO"]}, {"m": "CCN,CCO"}).to_dict() == {"m": 0.5}


def test_stereo_tautomer_regression_from_official_docstring():
    truth = {"m": "C=C(C)C1CCC2CCC(=O)C=C2C1"}
    assert mrr({"m": ["C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"]}, truth) == 1.0


def test_empty_truth_and_unknown_ids_raise():
    with pytest.raises(ValueError):
        mrr({}, {})
    with pytest.raises(ValueError):
        reciprocal_ranks({"typo": ["CCO"]}, {"m": "CCO"})


def test_official_cross_check_does_not_turn_empty_lists_into_hits():
    assert official_mrr({}, {"m": "C"}) == 0.0


def test_unparseable_answer_raises():
    with pytest.raises(ValueError):
        mrr({"m": ["CCO"]}, {"m": "not a molecule"})
