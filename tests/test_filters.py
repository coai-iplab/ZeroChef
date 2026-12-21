"""Post-processing filters: unknown names raise, averages are exact, causal filters never look
ahead."""
import numpy as np
import pytest

from zerochef.inference.temporal import FILTERS, decode, restrict_probs, smooth, smooth_probs


def _softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@pytest.fixture
def probs():
    return _softmax(np.random.default_rng(0).normal(0, 3, size=(200, 12)))


def test_unknown_filter_raises(probs):
    for q in ("median", "gaussian", "mode+median"):
        with pytest.raises(ValueError):
            decode(probs, q)


def test_every_declared_filter_works(probs):
    for q in FILTERS:
        assert decode(probs, q).shape == (200,)


def test_none_is_the_argmax(probs):
    assert np.array_equal(decode(probs, "none"), probs.argmax(-1))


def test_logit_mean_is_the_mean_of_the_logits():
    rng = np.random.default_rng(1)
    logits, k = rng.normal(0, 3, size=(200, 12)), 5
    pad = np.pad(logits, ((k // 2, k // 2), (0, 0)), mode="edge")
    expected = _softmax(np.stack([pad[i:i + k].mean(0) for i in range(200)]))
    assert np.allclose(smooth_probs(_softmax(logits), k, "logit_mean"), expected, atol=1e-12)


def test_averages_stay_distributions(probs):
    for how in ("mean", "logit_mean"):
        for causal in (False, True):
            p = smooth_probs(probs, 5, how, causal)
            assert p.shape == probs.shape and np.allclose(p.sum(-1), 1) and (p >= 0).all()


def test_kernel_one_changes_nothing(probs):
    for q in FILTERS:
        assert np.array_equal(decode(probs, q, kernel=1), probs.argmax(-1))


def test_the_mode_filter_invents_no_class():
    lab = np.array([0, 7, 7, 7, 0, 0, 0, 3, 0, 0])
    out = smooth(lab, 3)
    assert set(out.tolist()) <= set(lab.tolist())
    assert out[8] == 0 and out[3] == 7


def test_chained_filters_apply_both(probs):
    assert np.array_equal(decode(probs, "logit_mean+mode"), smooth(decode(probs, "logit_mean"), 5))


@pytest.mark.parametrize("centred, causal, delay", [
    ("mode", "mode_causal", 2), ("mean", "mean_causal", 2), ("logit_mean", "logit_mean_causal", 2),
    ("logit_mean+mode", "logit_mean_causal+mode_causal", 4)])
def test_causal_is_the_centred_filter_delayed(probs, centred, causal, delay):
    c, k = decode(probs, centred), decode(probs, causal)
    m = 2 * delay
    assert np.array_equal(k[delay + m:len(probs) - m], c[m:len(probs) - m - delay])


def test_causal_filters_do_not_look_ahead(probs):
    later = probs.copy()
    later[120:] = probs[::-1][:80]
    for q in ("mode_causal", "mean_causal", "logit_mean_causal", "logit_mean_causal+mode_causal"):
        assert np.array_equal(decode(probs, q)[:120], decode(later, q)[:120]), q


def test_restricted_probabilities_sum_to_one_and_keep_the_order():
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(30), size=50)
    cols = np.array([0, 3, 7, 11, 15])
    r = restrict_probs(p, cols)
    assert np.allclose(r.sum(-1), 1)
    assert np.array_equal(r.argsort(-1), p[:, cols].argsort(-1))


def test_restriction_changes_a_label_only_where_the_argmax_was_outside():
    p = np.random.default_rng(3).dirichlet(np.ones(30), size=200)
    cols = np.array([0, 1, 2, 3, 4])
    full = p.argmax(-1)
    restricted = cols[restrict_probs(p, cols).argmax(-1)]
    changed = full != restricted
    assert np.all(~np.isin(full[changed], cols))
    assert np.array_equal(full[~changed], restricted[~changed])
