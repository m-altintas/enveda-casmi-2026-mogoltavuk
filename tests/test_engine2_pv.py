import numpy as np
import pytest
from ms_entropy import calculate_entropy_similarity

from casmi.chem import neutral_mass as our_neutral_mass
from casmi.engine2 import pv

OUR_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def _pair(seed: int):
    rng = np.random.default_rng(seed)
    n = 12
    a_mz = np.sort(rng.uniform(50, 400, n)).astype(np.float32)
    b_mz = a_mz.copy()
    b_mz[n // 2:] = np.sort(rng.uniform(50, 400, n - n // 2))
    o = np.argsort(b_mz)
    return (a_mz, rng.uniform(0.01, 1, n).astype(np.float32)), (b_mz[o].astype(np.float32), rng.uniform(0.01, 1, n).astype(np.float32)[o])


@pytest.mark.parametrize("seed", range(5))
def test_entropy_sim_matches_ms_entropy(seed):
    (a_mz, a_it), (b_mz, b_it) = _pair(seed)
    qa = pv._clean(a_mz, a_it, 0.0, 256, 1.0, True)
    qb = pv._clean(b_mz, b_it, 0.0, 256, 1.0, True)
    ours = pv.entropy_sim(qa[0], qa[1], qb[0], qb[1], 0.01)
    ref = calculate_entropy_similarity(np.c_[a_mz, a_it], np.c_[b_mz, b_it], ms2_tolerance_in_da=0.01,
                                       clean_spectra=True, noise_threshold=0.0)
    assert ours == pytest.approx(ref, abs=1e-5)


def test_entropy_sim_self_is_one_and_shift_recovers_analog():
    mz = np.array([80.0, 121.0, 150.0, 205.0], np.float32)
    it = np.array([0.3, 1.0, 0.5, 0.8], np.float32)
    q = pv._clean(mz, it, 0.0, 256, 1.0, True)
    assert pv.entropy_sim(q[0], q[1], q[0], q[1], 0.01) == pytest.approx(1.0, abs=1e-6)
    shifted = (q[0] + 14.0157).astype(np.float32)
    assert pv.entropy_sim(q[0], q[1], shifted, q[1], 0.01) < 0.1
    assert pv.entropy_sim_shift(q[0], q[1], shifted, q[1], 0.01, -14.0157) == pytest.approx(1.0, abs=1e-5)


def test_neutral_mass_agrees_with_ours_on_test_adducts():
    prec = np.full(len(OUR_ADDUCTS), 400.123)
    theirs = pv.neutral_mass(prec, np.array(OUR_ADDUCTS, dtype=object))
    ours = np.array([our_neutral_mass(p, a) for p, a in zip(prec, OUR_ADDUCTS)])
    np.testing.assert_allclose(theirs, ours, atol=2e-3)  # electron-mass conventions differ by < 1 mDa


def test_rank_features_has_31_columns():
    rng = np.random.default_rng(0)
    cand = (rng.random((7, 64)) < 0.2).astype(np.uint8)
    ana = (rng.random((3, 64)) < 0.2).astype(np.uint8)
    x = pv.rank_features(cand, rng.random(7), ana, np.array([0.9, 0.5, 0.2]), rng.normal(size=64), rng.random(7))
    assert x.shape == (7, pv.N_FEAT) == (7, 31)
    assert np.isfinite(x).all()


def test_fragment_masses_of_ethanol():
    h, c, o = pv.AMU["H"], pv.AMU["C"], pv.AMU["O"]
    masses = pv.fragment_masses("CCO")
    expected = {2 * c + 6 * h + o, c + 3 * h, c + 3 * h + o, 2 * c + 5 * h, o + h}  # whole, CH3 | CH2OH, CH3CH2 | OH
    for m in expected:
        assert np.isclose(masses, m, atol=1e-6).any(), m
