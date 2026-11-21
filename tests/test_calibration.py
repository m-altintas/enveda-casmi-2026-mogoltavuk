import numpy as np
import pytest

from casmi.calibration import Calibration, fit, predict, tilt_weights


def test_tilt_weights_mean_one_and_monotone():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    w = tilt_weights(x, beta=0.5)
    assert w.mean() == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)


def test_tilt_weights_beta_zero_is_uniform():
    assert np.allclose(tilt_weights(np.array([0.0, 5.0, 9.0]), beta=0.0), 1.0)


def test_tilt_weights_negative_beta_rejected():
    with pytest.raises(ValueError):
        tilt_weights(np.array([0.0, 1.0]), beta=-0.1)


def test_predict_uniform_mix_and_zero_share():
    rr1 = np.array([1.0, 0.0])
    rr2 = np.array([0.5, 0.5])
    w = np.ones(2)
    # 0.2 * 0.5 + 0.8 * 0.5 = 0.5, then scaled by (1 - 0.4)
    assert predict(rr1, rr2, w, s1_share=0.2, zero_share=0.4) == pytest.approx(0.3)


def test_predict_rejects_bad_shapes():
    with pytest.raises(ValueError):
        predict(np.ones(3), np.ones(2), np.ones(3), 0.2, 0.0)


def test_fit_recovers_known_parameters():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.uniform(0, 8, n)
    # documentation-driven system decays with obscurity, spectral system does not
    pop = np.clip(1.0 - x / 6, 0, 1)
    spec = np.full(n, 0.4)
    systems = {"pop": (pop, pop), "spec": (spec, spec)}
    true = Calibration(beta=0.6, zero_share=0.25, s1_share=0.2)
    targets = {k: predict(*v, tilt_weights(x, true.beta), true.s1_share, true.zero_share) for k, v in systems.items()}
    cal = fit(systems, targets, x, s1_share=0.2, betas=np.round(np.arange(0, 1.51, 0.05), 2),
              zero_shares=np.round(np.arange(0, 0.61, 0.01), 2))
    assert cal.beta == pytest.approx(0.6, abs=0.06)
    assert cal.zero_share == pytest.approx(0.25, abs=0.02)


def test_fit_requires_targets_for_known_systems():
    with pytest.raises(KeyError):
        fit({"a": (np.ones(2), np.ones(2))}, {"b": 0.1}, np.zeros(2), 0.2, np.array([0.0]), np.array([0.0]))


def test_documentation_level_orders_and_floors_missing():
    from casmi.calibration import documentation_level

    lv = documentation_level(np.array([1.0, 10.0, np.nan, 100.0]))
    assert lv[0] > lv[1] > lv[3]
    assert lv[2] == pytest.approx(lv[3])
