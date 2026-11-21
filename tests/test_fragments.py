import numpy as np
import pytest

from casmi.chem import PROTON
from casmi.fragments import H_MASS, explained, fragment_masses, ion_masses, spectrum_score

pytest.importorskip("rdkit")


def test_ethanol_fragments_cover_whole_molecule_and_pieces():
    masses = fragment_masses("CCO")
    ch3, ch2oh, ch3ch2, oh = 15.023475, 31.018390, 29.039125, 17.002740
    whole = 46.041865
    for m in (ch3, ch2oh, ch3ch2, oh, whole):
        assert np.isclose(masses, m, atol=1e-4).any(), m


def test_ring_needs_two_cuts():
    one = fragment_masses("C1CCCCC1", max_cuts=1)
    two = fragment_masses("C1CCCCC1", max_cuts=2)
    assert len(one) == 1  # a single ring bond removal does not disconnect cyclohexane
    assert len(two) > 1


def test_bad_smiles_returns_none():
    assert fragment_masses("not a smiles") is None


def test_ion_masses_positive_and_negative():
    ions_pos = ion_masses(np.array([100.0]), positive=True, h_shift=1)
    assert np.allclose(ions_pos, 100.0 + PROTON + np.array([-H_MASS, 0, H_MASS]))
    ions_neg = ion_masses(np.array([100.0]), positive=False, h_shift=0)
    assert np.allclose(ions_neg, [100.0 - PROTON])


def test_explained_respects_tolerance():
    ions = np.array([100.0, 200.0])
    mask = explained(np.array([100.001, 150.0, 200.01]), ions)
    assert mask.tolist() == [True, False, False]


def test_spectrum_score_excludes_precursor_region():
    ions = np.array([50.0])
    mz = np.array([50.0, 70.0, 199.5])
    it = np.array([1.0, 1.0, 1.0])
    share, frac = spectrum_score(mz, it, precursor_mz=200.0, ions=ions)
    assert share == pytest.approx(0.5) and frac == pytest.approx(0.5)


def test_spectrum_score_nan_without_fragment_peaks():
    share, frac = spectrum_score(np.array([199.9]), np.array([1.0]), 200.0, np.array([50.0]))
    assert np.isnan(share) and np.isnan(frac)


def test_depth_weighted_score_credits_shallow_fragments_more():
    from casmi.fragments import depth_weighted_score

    mz = np.array([50.0, 70.0])
    it = np.array([1.0, 1.0])
    ions = [np.array([50.0]), np.array([50.0, 70.0])]
    assert depth_weighted_score(mz, it, 200.0, ions) == pytest.approx((1.0 + 0.5) / 2)


def test_rerank_reorders_only_the_top_block():
    from casmi.fragments import rerank

    mol = np.array(["a"] * 4)
    score = np.array([3.0, 2.0, 1.0, 0.0])
    fragw = np.array([0.0, 1.0, np.nan, 5.0])
    out = rerank(mol, score, fragw, weight=10.0, top=2)
    assert out[1] > out[0]  # fragment evidence lifts row 1 above row 0
    assert min(out[:2]) > max(out[2:])  # row 3 is outside the top block despite its fragw
    assert out[3] == 0.0 and out[2] == 1.0


def test_structure_fragw_matches_depth_weighted_mean():
    from casmi.fragments import structure_fragw

    masses = {1: np.array([50.0 - PROTON]), 2: np.array([50.0 - PROTON, 70.0 - PROTON])}
    spec = (np.array([50.0, 70.0]), np.array([1.0, 1.0]), 200.0, True)
    assert structure_fragw(masses, [spec], h_shift=0) == pytest.approx(0.75)


@pytest.mark.parametrize("smiles", ["CCO", "C1CCCCC1O", "OC1C(O)C(OC2=CC(O)=CC=C2)OC(CO)C1O",
                                    "CN(CC1=C(C=CC=N1)C(=O)O)CC2(CC2)C3=CC=C(C=C3)Br"])
def test_single_pass_depths_match_separate_enumerations(smiles):
    from itertools import combinations

    from rdkit import Chem

    from casmi.fragments import _components, _mask_mass, fragment_masses_by_depth

    mol = Chem.MolFromSmiles(smiles)
    table = Chem.GetPeriodicTable()
    atom_mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
                          for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(mol.GetNumAtoms())]
    for k, (i, j) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))
    got = fragment_masses_by_depth(smiles, (1, 2, 3))
    for d in (1, 2, 3):
        masks = {m for r in range(d + 1) for c in combinations(range(len(bonds)), r)
                 for m in _components(mol.GetNumAtoms(), adj, set(c))}
        want = np.unique(np.round([_mask_mass(m, atom_mass) for m in masks], 6))
        assert np.array_equal(got[d], want)


def test_smiles_fragw_never_raises():
    from casmi.fragments import smiles_fragw

    assert np.isnan(smiles_fragw(("not a smiles", [])))
    assert np.isnan(smiles_fragw((None, [(np.array([1.0]), np.array([1.0]), 2.0, True)])))
