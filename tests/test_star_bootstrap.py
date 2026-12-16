# AI-assisted (Claude): tests for scripts/27_star_bootstrap.py (15 Dec 2026)
import numpy as np
from conftest import load_script

from transit_hunter.metrics import recall_at_fpr


def _data(rng, shift, n=3000):
    y = (np.arange(n) % 2).astype(float)
    return y, rng.normal(size=n) + shift * y


def test_unit_weights_give_the_usual_recall():
    sb = load_script("27_star_bootstrap.py")
    y, s = _data(np.random.default_rng(0), 2.0)
    pos, neg = np.flatnonzero(y > 0.5), np.flatnonzero(y < 0.5)
    got = sb.recall(s, np.ones(pos.size, int), np.ones(neg.size, int), pos, neg)
    assert abs(got - recall_at_fpr(s, y, 0.01)) < 0.01


def test_weights_equal_repeating_the_windows():
    sb = load_script("27_star_bootstrap.py")
    rng = np.random.default_rng(1)
    y, s = _data(rng, 2.0, 600)
    w = rng.integers(0, 3, 600)
    pos, neg = np.flatnonzero(y > 0.5), np.flatnonzero(y < 0.5)
    ys, ss = np.repeat(y, w), np.repeat(s, w)
    p2, n2 = np.flatnonzero(ys > 0.5), np.flatnonzero(ys < 0.5)
    assert sb.recall(s, w[pos], w[neg], pos, neg) == sb.recall(ss, np.ones(p2.size, int), np.ones(n2.size, int), p2, n2)


def test_bootstrap_sees_a_real_difference_and_not_a_missing_one():
    sb = load_script("27_star_bootstrap.py")
    rng = np.random.default_rng(2)
    n = 3000
    y = (np.arange(n) % 2).astype(float)
    noise = rng.normal(size=n)
    good = np.stack([noise + 3.0 * y + 0.1 * rng.normal(size=n) for _ in range(3)])
    same = np.stack([noise + 3.0 * y + 0.1 * rng.normal(size=n) for _ in range(3)])
    worse = np.stack([noise + 2.0 * y + 0.1 * rng.normal(size=n) for _ in range(3)])
    t = sb.star_bootstrap(dict(ref=good, same=same, worse=worse), y, np.full(n, 10.0), np.arange(n) // 6, n_boot=200)
    assert t["same"][2] < 0 < t["same"][3]
    assert t["worse"][3] < 0


def test_reuse_takes_only_groups_with_the_same_number_of_models():
    mod = load_script("27_star_bootstrap.py")
    old = {"scores_a": np.zeros((2, 4)), "scores_b": np.zeros((3, 4))}
    have, todo = mod.split_reuse({"a": ["r0", "r1"], "b": ["r0", "r1"], "c": ["r0"]}, old)
    assert list(have) == ["a"] and list(todo) == ["b", "c"]
