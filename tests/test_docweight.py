import numpy as np

from casmi.docweight import coverage, doc_bins, doc_weights


def test_doc_bins_split_on_pubmed_and_substances():
    b = doc_bins(np.array([0.5, 0.5, 7.0]), np.array([0.0, 1.0, 0.0]))
    assert b[0] != b[1]  # PubMed flag separates
    assert b[2] > b[0]


def test_doc_weights_match_target_profile():
    # CV: 3 well documented, 1 poorly documented; target: all poorly documented.
    lsid, lpmid = np.array([6.5, 6.5, 6.5, 0.5]), np.array([1.0, 1.0, 1.0, 0.0])
    w = doc_weights(lsid, lpmid, np.full(10, 0.5), np.zeros(10))
    assert np.isclose(w.mean(), 1.0)
    assert w[3] > 0 and np.all(w[:3] == 0)


def test_doc_weights_identity_when_profiles_agree():
    lsid, lpmid = np.array([1.2, 3.3, 5.5]), np.array([0.0, 1.0, 1.0])
    assert np.allclose(doc_weights(lsid, lpmid, lsid, lpmid), 1.0)


def test_coverage_reports_unrepresented_target_share():
    assert coverage(np.array([6.5]), np.array([1.0]), np.array([6.5, 0.5]), np.array([1.0, 0.0])) == 0.5
