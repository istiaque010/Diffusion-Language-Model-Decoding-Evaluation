import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from paired import vnum, perm_T, n_needed


def sim(g, n=1000, k=3, flip=0.08, shift=None):
    p = np.where(g.random(n) < flip * 2, 0.5, (g.random(n) < 0.5).astype(float))
    q = np.clip(p[:, None] + (0 if shift is None else shift), 0, 1)
    return (g.random((n, k)) < q).astype(float)


def test_vnum_matches_true_variance():
    g = np.random.default_rng(0)
    n = 400
    p = np.where(g.random(n) < 0.2, 0.5, 0.0)
    true = (p * (1 - p)).sum() / n**2
    est = np.mean([vnum((g.random((n, 3)) < p[:, None]).astype(float)) for _ in range(2000)])
    assert abs(est / true - 1) < 0.03


def test_equals_half_mean_squared_change():
    D = np.random.default_rng(1).integers(-1, 2, (300, 3)).astype(float)
    c = np.mean([np.mean((D[:, i] - D[:, j]) ** 2) / 2 for i, j in ((0, 1), (0, 2), (1, 2))])
    assert abs(vnum(D) * 300 - c) < 1e-12


def test_perm_calibrated_when_independent():
    g = np.random.default_rng(2)
    r = np.mean([perm_T([sim(g, 300)], 199, g)[1] <= 0.05 for _ in range(300)])
    assert r < 0.09


def test_perm_detects_shared_shift():
    g = np.random.default_rng(3)
    assert (
        np.mean([perm_T([sim(g, 1000, shift=np.array([0, 0.04, -0.04]))], 199, g)[1] <= 0.05 for _ in range(60)]) > 0.8
    )


def test_correlated_gap_noise_is_smaller():
    g = np.random.default_rng(4)
    a = sim(g)
    assert vnum(a - a) == 0


def test_power_formula():
    assert n_needed(0.1, 2, 0) == 961 and abs(n_needed(0.1, 2, 0.8) / n_needed(0.1, 2, 0) - 2.043) < 0.01
