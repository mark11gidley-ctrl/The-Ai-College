import numpy as np

from aistudio.train.model import Example, LogReg, featurize_all


def _batch(texts, n_features=512):
    ex = featurize_all(texts, 2, n_features)
    return ex


TEXTS = ["refund the order please", "where is my package", "love this product", "broken on arrival",
         "cancel my subscription", "great service thanks"]
Y = np.array([0, 1, 2, 3, 0, 2])


def _model(n_features=512, n_classes=4, seed=1):
    m = LogReg(n_features, n_classes)
    rng = np.random.default_rng(seed)
    m.W[:] = rng.normal(0, 0.1, m.W.shape).astype(np.float32)
    return m


def test_sparse_grad_matches_dense_on_touched_features():
    m = _model()
    ex = _batch(TEXTS)
    loss_d, gW, gb = m.loss_and_grads(ex, Y)
    loss_s, uidx, gWu, gb_s = m.sparse_loss_and_grads(ex, Y)
    assert np.isclose(loss_d, loss_s)
    assert np.allclose(gb, gb_s)
    assert np.allclose(gW[:, uidx], gWu, atol=1e-6)
    untouched = np.setdiff1d(np.arange(m.n_features), uidx)
    assert np.all(gW[:, untouched] == 0)


def test_class_weights_and_smoothing_change_loss_but_match_between_paths():
    m = _model()
    ex = _batch(TEXTS)
    w = np.linspace(0.5, 2.0, len(ex))
    loss_plain, _, _ = m.loss_and_grads(ex, Y)
    loss_w, gW_w, _ = m.loss_and_grads(ex, Y, sample_w=w, smoothing=0.1)
    loss_sw, uidx, gWu, _ = m.sparse_loss_and_grads(ex, Y, sample_w=w, smoothing=0.1)
    assert not np.isclose(loss_plain, loss_w)
    assert np.isclose(loss_w, loss_sw)
    assert np.allclose(gW_w[:, uidx], gWu, atol=1e-6)


def test_lazy_adam_equals_dense_when_every_feature_is_present():
    F, C = 6, 3
    rng = np.random.default_rng(0)
    base = [Example(np.arange(F, dtype=np.int64), np.full(F, 1 / np.sqrt(F), dtype=np.float32)) for _ in range(4)]
    y = np.array([0, 1, 2, 0])
    dense = LogReg(F, C)
    lazy = LogReg(F, C)
    dense.W[:] = rng.normal(0, 0.1, dense.W.shape).astype(np.float32)
    lazy.W[:] = dense.W
    for _ in range(5):
        _, gW, gb = dense.loss_and_grads(base, y)
        dense.adamw_step(gW, gb, 0.05, 1e-3)
        _, uidx, gWu, gbs = lazy.sparse_loss_and_grads(base, y)
        assert uidx.size == F
        lazy.adamw_step_lazy(uidx, gWu, gbs, 0.05, 1e-3)
    assert np.allclose(dense.W, lazy.W, atol=1e-5)
    assert np.allclose(dense.mW, lazy.mW, atol=1e-6)
    assert np.allclose(dense.vb, lazy.vb, atol=1e-6)


def test_lazy_step_leaves_absent_features_alone():
    m = _model(n_features=64, n_classes=2)
    before = m.W.copy()
    ex = [Example(np.array([3, 7], dtype=np.int64), np.array([0.7, 0.7], dtype=np.float32))]
    _, uidx, gWu, gb = m.sparse_loss_and_grads(ex, np.array([1]))
    m.adamw_step_lazy(uidx, gWu, gb, 0.1, 0.0)
    changed = np.where((m.W != before).any(axis=0))[0]
    assert set(changed.tolist()) == {3, 7}
