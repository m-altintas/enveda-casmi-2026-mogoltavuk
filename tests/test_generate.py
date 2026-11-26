import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.generate import best_product, generate, insert_at, key14


def _mass(smi: str) -> float:
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(smi))


def test_one_edit_methylation_found():
    # phenol -> anisole: one O-methyl edit
    found = generate(["Oc1ccccc1"], _mass("COc1ccccc1"), depth=1)
    assert key14(Chem.MolFromSmiles("COc1ccccc1")) in found
    assert found[key14(Chem.MolFromSmiles("COc1ccccc1"))][0] == 1


def test_two_edits_glycoside_of_methylated():
    # catechol -> guaiacol hexoside: O-methyl then O-hexose
    target = "COc1ccccc1OC1OC(CO)C(O)C(O)C1O"
    found = generate(["Oc1ccccc1O"], _mass(target), depth=2)
    assert key14(Chem.MolFromSmiles(target)) in found


def test_only_products_in_window():
    target = _mass("COc1ccccc1")
    found = generate(["Oc1ccccc1"], target, ppm=10, depth=2)
    for _, (_, smi) in found.items():
        assert abs(_mass(smi) - target) <= target * 1e-5


def test_parent_at_target_is_depth_zero():
    found = generate(["CCO"], _mass("CCO"), depth=1)
    assert found[key14(Chem.MolFromSmiles("CCO"))][0] == 0


def test_deadline_stops_early():
    assert generate(["Oc1ccccc1"], _mass("COc1ccccc1"), depth=2, deadline=time.time() - 1) == {}


def test_bad_parent_ignored():
    assert generate(["not a smiles", ""], 100.0, depth=1) == {}


def test_best_product_excludes_and_scores():
    found = {"A": (1, "COc1ccccc1"), "B": (1, "Cc1ccccc1O")}
    fp_bits = np.arange(64)
    z = np.zeros(64, np.float32)
    assert best_product(found, z, fp_bits, exclude={"A", "B"}) is None
    k, smi, _ = best_product(found, z, fp_bits, exclude={"A"})
    assert (k, smi) == ("B", "Cc1ccccc1O")


def test_insert_at():
    assert insert_at(["a", "b", "c"], "x", 3) == ["a", "b", "x", "c"]
    assert insert_at(["a"], "x", 3) == ["a", "x"]
    assert insert_at([str(i) for i in range(25)], "x", 3)[2] == "x"
    assert len(insert_at([str(i) for i in range(25)], "x", 3)) == 25
