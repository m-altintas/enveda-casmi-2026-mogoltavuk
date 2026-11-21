import torch

from casmi.fingerprints import N_BITS
from casmi.peakformer import PeakTransformer, fourier


def _batch(b: int = 3, p: int = 8):
    torch.manual_seed(0)
    mz = torch.rand(b, p) * 500 + 50
    it = torch.rand(b, p)
    it[:, -3:] = 0.0  # padding
    prec = torch.full((b,), 600.0)
    adduct = torch.zeros(b, dtype=torch.long)
    mass = prec - 1.007
    return mz, it, prec, adduct, mass


def test_fourier_shape_and_range():
    f = fourier(torch.tensor([100.0, 200.0]), 16)
    assert f.shape == (2, 32)
    assert f.abs().max() <= 1.0


def test_fourier_separates_mass_defect():
    a, b = fourier(torch.tensor([300.0]), 32), fourier(torch.tensor([300.05]), 32)
    assert (a - b).abs().max() > 0.1


def test_output_shapes_and_unit_embedding():
    model = PeakTransformer(d_model=32, layers=1, heads=4, n_freq=8, dim=16).eval()
    logits, z = model(*_batch())
    assert logits.shape == (3, N_BITS)
    assert z.shape == (3, 16)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)


def test_padding_peaks_are_ignored():
    model = PeakTransformer(d_model=32, layers=2, heads=4, n_freq=8, dim=16, dropout=0.0).eval()
    mz, it, prec, adduct, mass = _batch()
    out1 = model(mz, it, prec, adduct, mass)[1]
    mz2 = mz.clone()
    mz2[:, -3:] = 999.0  # change only padded slots
    out2 = model(mz2, it, prec, adduct, mass)[1]
    assert torch.allclose(out1, out2, atol=1e-5)


def test_peak_order_does_not_matter():
    model = PeakTransformer(d_model=32, layers=2, heads=4, n_freq=8, dim=16, dropout=0.0).eval()
    mz, it, prec, adduct, mass = _batch()
    perm = torch.randperm(mz.shape[1])
    a = model(mz, it, prec, adduct, mass)[1]
    b = model(mz[:, perm], it[:, perm], prec, adduct, mass)[1]
    assert torch.allclose(a, b, atol=1e-5)
