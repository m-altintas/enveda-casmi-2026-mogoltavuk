import numpy as np
import torch

from casmi.contrastive import DualHeadMLP, StructureEncoder, info_nce, isomer_windows, sample_decoys
from casmi.fpmodel import N_FEATURES


def test_isomer_windows_cover_same_mass_structures():
    mass = np.array([100.0, 100.0005, 100.1, 200.0])
    lo, hi = isomer_windows(mass, ppm=10.0)
    assert (lo[0], hi[0]) == (0, 2)  # 5 ppm apart: same window
    assert (lo[2], hi[2]) == (2, 3)
    assert (lo[3], hi[3]) == (3, 4)


def test_isomer_windows_require_sorted_masses():
    import pytest

    with pytest.raises(ValueError):
        isomer_windows(np.array([2.0, 1.0]), ppm=10.0)


def test_sample_decoys_stay_in_window_and_avoid_positive():
    lo = torch.tensor([0, 5])
    hi = torch.tensor([4, 6])  # second row has no decoy besides itself
    pos = torch.tensor([1, 5])
    idx, valid = sample_decoys(lo, hi, pos, k=50, generator=torch.Generator().manual_seed(0))
    assert idx.shape == (2, 50)
    assert ((idx[0] >= 0) & (idx[0] < 4)).all()
    assert not (valid[0] & (idx[0] == 1)).any()
    assert not valid[1].any()


def test_info_nce_prefers_matching_pairs():
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    good = info_nce(z, z, torch.zeros(4, 0, 8), torch.zeros(4, 0, dtype=torch.bool), temp=0.1)
    bad = info_nce(z, z.roll(1, 0), torch.zeros(4, 0, 8), torch.zeros(4, 0, dtype=torch.bool), temp=0.1)
    assert good < bad


def test_info_nce_ignores_invalid_decoys():
    z = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
    dec = z[:, None, :].expand(3, 2, 8)  # decoys identical to the positive: would hurt if counted
    none = torch.zeros(3, 2, dtype=torch.bool)
    base = info_nce(z, z, torch.zeros(3, 0, 8), torch.zeros(3, 0, dtype=torch.bool), temp=0.1)
    assert torch.isclose(info_nce(z, z, dec, none, temp=0.1), base)


def test_dual_head_shapes_and_unit_embeddings():
    m = DualHeadMLP(hidden=32, dim=16, n_bits=64)
    logits, z = m(torch.randn(5, N_FEATURES))
    assert logits.shape == (5, 64) and z.shape == (5, 16)
    assert torch.allclose(z.norm(dim=1), torch.ones(5), atol=1e-5)
    s = StructureEncoder(n_bits=64, dim=16)(torch.randint(0, 2, (7, 64)).float())
    assert s.shape == (7, 16)


def test_molecule_outputs_average_per_molecule():
    from casmi.contrastive import molecule_outputs

    m = DualHeadMLP(hidden=16, dim=8, n_bits=32).eval()
    x = torch.randn(5, N_FEATURES)
    ids, p, e = molecule_outputs(m, np.array(["b", "a", "b", "a", "a"]), x, chunk=2)
    assert list(ids) == ["a", "b"] and p.shape == (2, 32) and e.shape == (2, 8)
    with torch.no_grad():
        full = torch.sigmoid(m(x)[0])
    assert np.allclose(p[0], full[[1, 3, 4]].mean(0).numpy(), atol=1e-5)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-5)


def test_pick_negatives_prefers_documented_and_excludes():
    from casmi.contrastive import pick_negatives

    ik14 = np.array(["A", "B", "C", "D", "E"])
    lsid = np.array([5.0, 4.0, 3.0, 0.0, 9.0])
    rng = np.random.default_rng(0)
    idx = pick_negatives(ik14, lsid, exclude={"E"}, k=2, top=3, rng=rng)
    assert len(idx) == 2 and set(idx.tolist()) <= {0, 1, 2}  # top 3 by lsid after dropping E
    idx = pick_negatives(ik14, lsid, exclude={"E"}, k=10, top=3, rng=rng)
    assert sorted(idx.tolist()) == [0, 1, 2]


def test_pick_negatives_empty_window():
    from casmi.contrastive import pick_negatives

    idx = pick_negatives(np.array([], dtype=str), np.array([]), exclude=set(), k=4, top=10,
                         rng=np.random.default_rng(0))
    assert len(idx) == 0


def test_load_dual_restores_bit_width(tmp_path):
    from casmi.contrastive import load_dual

    m, s = DualHeadMLP(hidden=32, dim=16, n_bits=72), StructureEncoder(n_bits=72, dim=16)
    ckpt = {"state": m.state_dict(), "struct_state": s.state_dict(), "hidden": 32, "dim": 16, "arch": "mlp",
            "n_bits": 72, "fp_kind": "mfp"}
    torch.save(ckpt, tmp_path / "m.pt")
    m2, s2 = load_dual(tmp_path / "m.pt", torch.device("cpu"))
    assert m2.fp_head.out_features == 72 and s2.net[0].in_features == 72
