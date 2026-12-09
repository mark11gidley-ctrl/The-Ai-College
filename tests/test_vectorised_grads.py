import numpy as np

from aistudio.train.model import Example, LogReg, featurize_all, softmax


def _reference(model, batch, y):
    """The original per-example maths, kept as the reference for the vectorised version."""
    W, b = model.W, model.b
    gW = np.zeros_like(model.W)
    gb = np.zeros_like(model.b)
    loss = 0.0
    for i, ex in enumerate(batch):
        z = W[:, ex.idx] @ ex.val + b
        p = softmax(z.astype(np.float64))
        loss += -np.log(max(p[y[i]], 1e-12))
        g = p.astype(np.float32)
        g[y[i]] -= 1.0
        np.add.at(gW.T, ex.idx, np.outer(ex.val, g))
        gb += g
    return float(loss), gW, gb


def test_vectorised_matches_reference_including_empty_rows():
    rng = np.random.default_rng(0)
    texts = [f"w{rng.integers(0, 50)} w{rng.integers(0, 50)} x{i % 7}" for i in range(40)] + ["", "   "]
    batch = featurize_all(texts, 2, 2 ** 10)
    y = rng.integers(0, 4, size=len(batch))
    m = LogReg(2 ** 10, 4)
    m.W[:] = rng.normal(0, 0.1, size=m.W.shape).astype(np.float32)
    m.b[:] = rng.normal(0, 0.1, size=m.b.shape).astype(np.float32)
    loss, gW, gb = m.loss_and_grads(batch, y)
    rl, rgW, rgb = _reference(m, batch, y)
    assert abs(loss - rl) < 1e-3
    assert np.allclose(gW, rgW, atol=1e-5) and np.allclose(gb, rgb, atol=1e-5)
    assert np.allclose(m.logits(batch), np.stack([m.W[:, e.idx] @ e.val + m.b if len(e.idx) else m.b
                                                   for e in batch]), atol=1e-5)
