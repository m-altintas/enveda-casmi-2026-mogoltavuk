import numpy as np
import pytest
import torch

from casmi.fingerprints import N_BITS
from casmi.specval import CandidateSet, _unpack, answer_rank, evaluate, same_formula_mask


def test_answer_rank_ties_share_mean_rank():
    assert answer_rank(np.array([0.9, 0.5, 0.1]), 0) == 1.0
    assert answer_rank(np.array([0.9, 0.5, 0.1]), 2) == 3.0
    assert answer_rank(np.array([0.5, 0.5, 0.1]), 1) == 1.5


def test_unpack_matches_numpy():
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, size=(4, N_BITS // 8), dtype=np.uint8)
    ref = np.unpackbits(packed, axis=1)[:, :N_BITS].astype(np.float32)
    assert np.array_equal(_unpack(torch.from_numpy(packed)).numpy(), ref)


class _Echo(torch.nn.Module):
    """Model whose fingerprint output is the input bits and embedding a fixed projection."""

    def __init__(self, proj: torch.Tensor):
        super().__init__()
        self.proj = proj

    def forward(self, bits: torch.Tensor):
        logits = torch.where(bits > 0, 20.0, -20.0)
        return logits, torch.nn.functional.normalize(bits @ self.proj, dim=1)


class _Senc(torch.nn.Module):
    def __init__(self, proj: torch.Tensor):
        super().__init__()
        self.proj = proj

    def forward(self, bits: torch.Tensor):
        return torch.nn.functional.normalize(bits @ self.proj, dim=1)


def test_evaluate_perfect_model_scores_one():
    rng = np.random.default_rng(1)
    cands = rng.integers(0, 2, size=(6, N_BITS)).astype(np.uint8)
    packed = np.packbits(cands, axis=1)
    # two molecules, three candidates each; answers at index 2 and 0
    cs = CandidateSet("t", query_rows=np.array([10, 11, 12]), query_mol=np.array(["A", "A", "B"]),
                      mols=np.array(["A", "B"]), offsets=np.array([0, 3, 6]), packed=packed,
                      answer=np.array([2, 0]))
    truth = {10: cands[2], 11: cands[2], 12: cands[3]}
    proj = torch.randn(N_BITS, 16, generator=torch.Generator().manual_seed(0))

    def inputs(rows):
        return (torch.from_numpy(np.stack([truth[r] for r in rows]).astype(np.float32)),)

    out = evaluate(cs, _Echo(proj), _Senc(proj), inputs, torch.device("cpu"))
    assert out["t_tani_mrr"] == pytest.approx(1.0)
    assert out["t_emb_mrr"] == pytest.approx(1.0)
    assert out["t_tani_top1"] == pytest.approx(1.0)
    assert out["t_lsum_mrr"] == pytest.approx(1.0)


def test_same_formula_mask_keeps_answer_mass_group():
    mol = np.array(["a", "a", "a", "b", "b"])
    err = np.array([1.234, 1.2341, -3.0, 0.5, 0.9])  # same formula -> same mass error
    hit = np.array([True, False, False, False, True])
    assert same_formula_mask(mol, err, hit).tolist() == [True, True, False, False, True]


def test_same_formula_mask_drops_molecules_without_answer():
    mol = np.array(["a", "a"])
    assert not same_formula_mask(mol, np.array([0.1, 0.1]), np.array([False, False])).any()


def test_unpack_keeps_full_packed_width():
    packed = np.random.default_rng(1).integers(0, 256, size=(3, 866), dtype=np.uint8)
    out = _unpack(torch.from_numpy(packed)).numpy()
    assert out.shape == (3, 866 * 8)
    assert np.array_equal(out, np.unpackbits(packed, axis=1).astype(np.float32))
