"""Select nonlinear responses on the development inputs without answer labels."""
import time

import numpy as np
from scipy.linalg import qr

from decode import Decoder
from settings import BUDGETS, MAIN, RIDGE, RANDOM, METHODS, LEVELS, development


def record_full(d, w):
    tape = {}
    full = {k: w[k] for i in LEVELS for k in ("gate"+str(i), "up"+str(i), "down"+str(i), "mnorm"+str(i))}
    teacher = Decoder({**d, **full})
    a, b = np.asarray(development()).T
    def record(name, t, x):
        if name.startswith(("gate", "up", "channel", "mlp")):
            tape.setdefault(name, []).append(x)
    digits, scores = teacher.generate(a, b, record=record)
    return teacher, {name: np.stack(vals) for name, vals in tape.items()}, digits, scores


def selection(w, tape):
    gen = [np.random.default_rng(s) for s in RANDOM]
    for i in LEVELS:
        k = str(i)
        change = tape["channel"+k]
        signal = (change-change.mean(1, keepdims=True)).reshape(-1, 4864)
        assert signal.shape == (4*261, 4864)
        length = np.linalg.norm(w["down"+k], axis=1)
        norm = np.linalg.norm(signal, axis=0)
        weighted = np.asfortranarray(signal*length)
        # No response labels. R is returned for the whole pivoted matrix.
        r, order = qr(weighted, mode="r", pivoting=True, overwrite_a=True, check_finite=True)
        assert np.all(np.abs(r.diagonal()[:512]) > 0)
        methods = {
            "pivot": order, "variance": np.argsort(-norm, kind="stable"),
            "norm": np.argsort(-length*norm, kind="stable"),
            **{f"random{j}": g.permutation(len(order)) for j, g in enumerate(gen)}
        }
        assert tuple(methods) == METHODS
        ranked = {method: col[:max(BUDGETS) if method == "pivot" else MAIN].tolist()
                  for method, col in methods.items()}
        print("ranking", i, time.ctime(), ranked["pivot"][:5], flush=True)
        yield i, ranked


def combine(w, tape, ranks, method="pivot", count=MAIN):
    """Each fitted down row equals its original plus a prediction of omitted writes."""
    arrays, diagnostics = {}, {}
    for i in LEVELS:
        k = str(i)
        cols = np.sort(np.asarray(ranks[i][method][:count], dtype=int))
        assert len(set(cols)) == count
        x = tape["channel"+k][:, :, cols]
        y = tape["mlp"+k]
        x0, y0 = x.mean(1), y.mean(1)
        change = (x-x0[:, None]).reshape(-1, count)
        signal = (y-y0[:, None]).reshape(-1, 896)
        orig = w["down"+k][cols]
        error = signal-change@orig
        mat = change.T@change
        lam = RIDGE*np.trace(mat)/count
        assert lam > 0
        mat.flat[::count+1] += lam
        coef = np.linalg.solve(mat, change.T@error)
        down = orig+coef
        # Check optimality and independence of the step intercepts.
        residual = signal-change@down
        rel = np.linalg.norm(change.T@residual-lam*coef)/np.linalg.norm(change.T@signal)
        assert rel < 1.e-10
        fraction = lambda e: float(1.-np.sum(e*e)/np.sum(signal*signal))
        diagnostics[i] = dict(raw=fraction(error), corrected=fraction(residual),
                              norm=float(np.linalg.norm(coef)/np.linalg.norm(orig)),
                              ridge=float(lam), residual=float(rel))
        arrays["mnorm"+k] = w["mnorm"+k]
        arrays["mean"+k] = y0
        arrays["down"+k] = down
        arrays["raw"+k] = orig
        arrays["channels"+k] = cols
        arrays["a0"+k] = x0
        for v in ("gate", "up"):
            arrays[v+k] = np.ascontiguousarray(w[v+k][:, cols])
            arrays[v[0]+"0"+k] = tape[v+k][:, :, cols].mean(1)
    return arrays, diagnostics
