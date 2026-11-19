import numpy as np
import torch

from casmi.fpmodel import ADDUCTS, FRAG_MAX, LOSS_MAX, N_FEATURES, FingerprintMLP, adduct_index, featurize


def test_adduct_index_unknown_goes_last():
    idx = adduct_index(["[M+H]+", "[3M+Fe]+"])
    assert idx[0] == ADDUCTS.index("[M+H]+") and idx[1] == len(ADDUCTS)


def test_featurize_bins_fragments_losses_and_metadata():
    mz = torch.tensor([[100.2, 150.6, 0.0], [99.9, 0.0, 0.0]])
    it = torch.tensor([[1.0, 0.25, 0.0], [0.04, 0.0, 0.0]])
    prec = torch.tensor([200.0, 1500.0])
    add = torch.tensor([0, len(ADDUCTS)])
    mass = torch.tensor([198.99, float("nan")])
    x = featurize(mz, it, prec, add, mass)
    assert x.shape == (2, N_FEATURES)
    assert x[0, 100] == 1.0 and x[0, 151] == 0.5 and x[0, 0] == 0.0  # padding ignored
    assert x[0, FRAG_MAX + 100] == 1.0 and x[0, FRAG_MAX + 49] == 0.5
    assert x[1, 100] == torch.tensor(0.2)
    assert x[1, FRAG_MAX : FRAG_MAX + LOSS_MAX].sum() == 0  # loss 1400 is out of range
    assert x[0, FRAG_MAX + LOSS_MAX] == 1.0 and x[1, FRAG_MAX + LOSS_MAX + len(ADDUCTS)] == 1.0
    assert np.isclose(x[0, -1].item(), 0.19899) and x[1, -1] == 0.0


def test_model_output_shape():
    m = FingerprintMLP(hidden=32, n_bits=16)
    assert m(torch.zeros(3, N_FEATURES)).shape == (3, 16)


def test_molecule_probs_averages_spectra(tmp_path):
    from casmi.fpmodel import load_model, molecule_probs

    m = FingerprintMLP(hidden=8)
    torch.save({"state": m.state_dict(), "hidden": 8}, tmp_path / "m.pt")
    model = load_model(tmp_path / "m.pt", torch.device("cpu"))
    mz = np.array([[100.0, 0.0], [120.0, 0.0], [90.0, 0.0]], dtype=np.float32)
    it = np.array([[1.0, 0.0]] * 3, dtype=np.float32)
    p = molecule_probs(model, np.array(["a", "a", "b"]), mz, it, np.array([200.0] * 3),
                       np.array(["[M+H]+"] * 3), np.array([199.0] * 3), torch.device("cpu"))
    assert list(p.index) == ["a", "b"] and p.shape[1] == 2048
    assert ((p.to_numpy() > 0) & (p.to_numpy() < 1)).all()
