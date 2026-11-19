import numpy as np
import pytest

from casmi.pubchem import PARTS, CandidateDB


def _write_part(root, prefix, mass, ik14, lsid, lpmid, smiles=None):
    sub = root / "casmi26-pubchem-tier" if prefix == "pc" else root
    sub.mkdir(exist_ok=True)
    np.save(sub / f"{prefix}_mass.npy", np.asarray(mass, dtype=np.float64))
    np.save(root / f"{prefix}_ik14.npy", np.asarray(ik14, dtype="S14"))
    np.save(root / f"{prefix}_lsid.npy", np.asarray(lsid, dtype=np.float16))
    np.save(root / f"{prefix}_lpmid.npy", np.asarray(lpmid, dtype=np.float16))
    if smiles is not None:
        buf = "".join(smiles).encode()
        off = np.cumsum([0] + [len(s) for s in smiles]).astype(np.int64)
        np.save(sub / f"{prefix}_smiles.npy", np.frombuffer(buf, dtype=np.uint8))
        np.save(sub / f"{prefix}_off.npy", off)


@pytest.fixture
def db_dir(tmp_path):
    _write_part(
        tmp_path, "pc",
        mass=[100.0, 200.0, 200.001, 200.001, 300.0],
        ik14=[b"A" * 14, b"B" * 14, b"C" * 14, b"C" * 14, b"D" * 14],
        lsid=[1.0, 2.0, 0.5, 3.0, 1.0],
        lpmid=[0.0, 1.0, 0.0, 0.0, 0.0],
        smiles=["C", "CC", "CCC", "CCO", "CCCC"],
    )
    np.save(tmp_path / "pc_np.npy", np.array([0, 1, 4, 2, 0], dtype=np.uint8))
    np.save(tmp_path / "delta_pc_np.npy", np.array([7], dtype=np.uint8))  # ignored on purpose
    _write_part(tmp_path, "delta_pc", [200.0005], [b"E" * 14], [4.0], [4.0], smiles=["CN"])
    _write_part(tmp_path, "growth_pc", [500.0], [b"F" * 14], [0.0], [0.0], smiles=["CF"])
    return tmp_path


def test_parts_order():
    assert PARTS == ("pc", "delta_pc", "growth_pc")


def test_window_spans_all_parts_and_dedups_by_key(db_dir):
    db = CandidateDB.open(db_dir)
    w = db.window(200.0, ppm=10)
    assert sorted(w["ik14"]) == ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "EEEEEEEEEEEEEE"]
    c = w.set_index("ik14").loc["CCCCCCCCCCCCCC"]
    assert c["lsid"] == pytest.approx(3.0)  # best-documented row of the key wins
    assert c["smiles"] == "CCO"
    assert db.window(200.0, ppm=10, with_smiles=False).columns.tolist() == [
        "ik14", "lsid", "lpmid", "mass", "np", "part", "row"]
    assert c["np"] == 2 and w.set_index("ik14").loc["EEEEEEEEEEEEEE", "np"] == -1  # delta ships no np file


def test_window_empty_and_nan(db_dir):
    db = CandidateDB.open(db_dir)
    assert db.window(150.0, ppm=10).empty
    assert db.window(float("nan"), ppm=10).empty


def test_open_without_smiles(tmp_path):
    _write_part(tmp_path, "pc", [100.0], [b"A" * 14], [1.0], [0.0])
    db = CandidateDB.open(tmp_path, parts=("pc",))
    assert db.window(100.0, ppm=10, with_smiles=False)["ik14"].tolist() == ["A" * 14]
    with pytest.raises(FileNotFoundError):
        db.window(100.0, ppm=10, with_smiles=True)


def test_open_can_skip_smiles(db_dir):
    db = CandidateDB.open(db_dir, smiles=False)
    with pytest.raises(FileNotFoundError):
        db.window(200.0, ppm=10)


def test_open_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        CandidateDB.open(tmp_path / "nope")
