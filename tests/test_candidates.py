import numpy as np
import pandas as pd

from casmi.candidates import merge_tables, pubchem_table
from casmi.pubchem import CandidateDB
from tests.test_pubchem import db_dir  # noqa: F401  (fixture)


def test_pubchem_table_caps_by_documentation(db_dir):  # noqa: F811
    db = CandidateDB.open(db_dir)
    t = pubchem_table(db, pd.Series({"m1": 200.0, "m2": 999.0}), ppm=10, cap=2, with_smiles=True)
    assert t["molecule_id"].tolist() == ["m1", "m1"]
    assert t["ik14"].tolist() == ["E" * 14, "C" * 14]  # cap keeps the highest lsid: E (4), C (3); B (2) drops
    assert t["pc_smiles"].tolist() == ["CN", "CCO"]
    assert t["pop"].tolist() == [8.0, 3.0]
    assert np.allclose(t["mass_err_ppm"], [2.5, 5.0]) and t["np"].tolist() == [-1, 2]
    assert t["lsid"].dtype == np.float32 and t["np"].dtype == np.int16  # empty window of m2 dropped


def test_pubchem_table_all_empty(db_dir):  # noqa: F811
    t = pubchem_table(CandidateDB.open(db_dir), pd.Series({"m": 999.0}))
    assert t.empty and "pop" in t


def test_merge_tables_joins_on_raw_key():
    pc = pd.DataFrame({"molecule_id": ["m"], "ik14": ["RAW1"], "lsid": [1.0], "lpmid": [0.0], "pop": [1.0],
                       "part": ["pc"], "row": [0]})
    lib = pd.DataFrame({"molecule_id": ["m", "m"], "ik14c": ["CAN1", "CAN2"], "smiles": ["s1", "s2"], "cos": [0.8, 0.4]})
    t = merge_tables(pc, lib, pd.Series({"CAN1": "RAW1"}))
    assert len(t) == 2
    one = t.set_index("ik14").loc["RAW1"]
    assert one["cos"] == 0.8 and one["pop"] == 1.0 and one["lib_smiles"] == "s1"
    two = t.set_index("ik14").loc["CAN2"]
    assert two["pop"] == 0.0 and np.isnan(two["lsid"])
