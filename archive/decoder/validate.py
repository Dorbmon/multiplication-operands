"""Independent checks of attention, channel restriction, and output vocabulary."""
import numpy as np
from safetensors import safe_open

from decode import Decoder
from settings import LEVELS, HEADS


def norm(x, weights):
    d = np.einsum("ij,ij->i", x, x)/x.shape[1]
    return x*weights[None, :]/np.sqrt(d[:, None]+1.e-6)


def unroll(teacher_w, bank, early, small, rows, force, raw=False):
    """Re-evaluate the full 14-head attention and all 4,864 gates in each layer.

    Choose only the six desired heads after the attention. For a small
    circuit, select the activated columns after the full MLP product.
    Prediction of omitted writes is separate from the selected write.
    """
    w = teacher_w
    n, b = np.array(rows).T
    z = np.zeros_like(n)
    cache = {}
    digits, scores = [], []
    group = np.arange(14)//7
    for t in range(4):
        x = early.explicit(t, z, n, b, ("11T", "10U", "11U", "7R"))[0]
        for i in LEVELS:
            k = str(i)
            if i != 16:
                h = np.broadcast_to(bank["neutral"+k][t], (len(n), 14, 64)).copy()
                if i in HEADS:
                    y = norm(x, w["anorm"+k])
                    def project(p):
                        a = (y@w[p+"weight"+k]+w[p+"bias"+k]).reshape(len(n), -1, 64)
                        if p != "v":
                            c = np.roll(a, 32, axis=-1)
                            c[..., :32] *= -1
                            a = a*bank["cos"][0, t]+c*bank["sin"][0, t]
                        return a
                    q = project("q")
                    cache.setdefault(i, []).append(np.stack([project("k"), project("v")]))
                    prompt = bank["base"][i-16]
                    base = np.broadcast_to(prompt[:, None], (2, len(n), *prompt.shape[1:]))
                    kv = np.concatenate([base, np.stack(cache[i], axis=3)], axis=3)
                    for head in HEADS[i]:
                        keys, vals = kv[:, :, group[head]]
                        prob = np.einsum("bc,blc->bl", q[:, head], keys)/np.sqrt(64.)
                        prob = np.exp(prob-np.max(prob, 1, keepdims=True))
                        prob /= np.sum(prob, 1, keepdims=True)
                        h[:, head] = np.einsum("bl,blc->bc", prob, vals)
                x += h.reshape(len(n), -1)@w["output"+k]
            y = norm(x, w["mnorm"+k])
            gate, up = y@w["gate"+k], y@w["up"+k]
            activation = gate/(1.+np.exp(-gate))*up
            keep = small["channels"+k]
            centered = activation[:, keep]-small["a0"+k][t]
            # Explicit write and prediction in two separate paths.
            write = centered@w["down"+k][keep]
            if not raw:
                write += centered@(small["down"+k]-w["down"+k][keep])
            x += small["mean"+k][t]+write
        score = norm(x, w["final"])@w["digit"].T
        digits.append(score.argmax(1))
        scores.append(score)
        z = 10*z+np.where(force[:, t] == 10, 0, force[:, t])
    return np.stack(digits, axis=1), np.stack(scores, axis=1)


def compare(w, bank, early, small, rows, batch=135):
    out = {}
    for raw in (False, True):
        d = Decoder(small)
        y, z = d.generate(*np.asarray(rows).T, raw=raw)
        parts = [unroll(w, bank, early, small, rows[t:t+batch], y[t:t+batch], raw)
                 for t in range(0, len(rows), batch)]
        a, b = (np.vstack(v) for v in zip(*parts))
        err = float(np.max(np.abs(z-b)))
        assert np.array_equal(y, a) and err < 1.e-8
        out["raw" if raw else "folded"] = err
    return out


def vocabulary(file, table, vectors, logits):
    """All-vocabulary top token on each reached history, in blocks on CPU."""
    x = np.stack(vectors, axis=1)
    assert x.shape[1:] == (4, 896) and x.shape[:2] == logits.shape[:2]
    assert np.isfinite(x).all()
    x = x.reshape(-1, 896)
    top = np.full(len(x), -np.inf)
    ids = np.zeros(len(x), dtype=np.int64)
    candidates = np.asarray([*range(15, 25), 198])
    assert np.allclose(x@table.T, logits.reshape(-1, 11), rtol=0, atol=1.e-10)
    with safe_open(file, framework="pt", device="cpu") as f:
        w = f.get_tensor("model.embed_tokens.weight")
        for j in range(0, len(w), 2048):
            z = x@w[j:j+2048].float().numpy().astype(float).T
            iy = z.argmax(1)
            winner = z[np.arange(len(z)), iy]
            better = winner > top
            ids[better] = j+iy[better]
            top[better] = winner[better]
    winner = candidates[logits.argmax(-1).ravel()]
    numeric = np.isin(ids, candidates)
    assert np.array_equal(ids[numeric], winner[numeric])
    assert np.all(top+1.e-8 >= logits.max(-1).ravel())
    return ids.reshape(-1, 4)
