import numpy as np
import pytest

from casmi.chem import ADDUCT_SHIFTS, exact_mass, neutral_mass, ppm_window

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
M_CAFFEINE = 194.080376


def test_exact_mass_of_caffeine():
    assert exact_mass(CAFFEINE) == pytest.approx(M_CAFFEINE, abs=1e-5)
    assert np.isnan(exact_mass("not a molecule"))


@pytest.mark.parametrize(
    "adduct, precursor",
    [
        ("[M+H]+", 195.087652),
        ("[M+Na]+", 217.069596),
        ("[M-H]-", 193.073100),
        ("[M+CH2O2-H]-", 239.078580),
        ("[M+Cl]-", 229.049778),
        ("[M-H2O+H]+", 177.077087),
    ],
)
def test_neutral_mass_inverts_the_adduct(adduct, precursor):
    assert neutral_mass(precursor, adduct) == pytest.approx(M_CAFFEINE, abs=2e-4)


def test_all_test_adducts_are_known():
    from casmi.splits import TEST_ADDUCTS

    assert TEST_ADDUCTS <= set(ADDUCT_SHIFTS)


def test_unknown_adduct_gives_nan():
    assert np.isnan(neutral_mass(100.0, "[3M+Fe]+"))


def test_ppm_window():
    lo, hi = ppm_window(1_000_000.0, 10)
    assert (lo, hi) == pytest.approx((999_990.0, 1_000_010.0))


def test_in_any_window():
    from casmi.chem import in_any_window

    values = np.array([100.0, 100.002, 150.0, 200.0005])
    centers = np.array([200.0, np.nan, 100.0])
    assert in_any_window(values, centers, ppm=10).tolist() == [True, False, False, True]
    assert not in_any_window(values, np.array([np.nan]), ppm=10).any()
