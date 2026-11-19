import numpy as np
import pandas as pd

from casmi.dedup import find_spectral_copies
from casmi.splits import KEY, Split

META = pd.DataFrame({KEY: ["A", "A", "A", "B", "A"]})
MZ = np.array([[50, 60], [50, 60], [50, 90], [50, 60], [50, 60.004]], dtype=np.float32)
IT = np.array([[1, 0.5], [1, 0.5], [1, 0.5], [1, 0.5], [1, 0.5]], dtype=np.float32)


def test_copies_are_same_structure_and_near_identical():
    split = Split("t", np.array([0]), {"A": "CCO"}, n_rows=5)
    copies = find_spectral_copies(META, split, MZ, IT, threshold=0.99)
    # row 1 identical, row 4 within the same bin; row 2 differs; row 3 is another structure
    assert copies.tolist() == [1, 4]


def test_withheld_copies_leave_the_s1_reference(tmp_path):
    meta = pd.DataFrame(
        {KEY: ["A", "A", "B"], "ingest_lib": ["x", "y", "y"], "adduct": ["[M+H]+"] * 3,
         "num_peaks": [1, 2, 3], "precursor_mz": [1.0, 2.0, 3.0]}
    )
    split = Split("t", np.array([0]), {"A": "CCO"}, n_rows=3, s1_copies=np.array([1]))
    assert split.reference_rows(meta, "S1").tolist() == [2]
    split.save(tmp_path / "s.npz")
    assert Split.load(tmp_path / "s.npz") == split
