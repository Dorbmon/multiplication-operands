"""Free greedy decoder using two separate operands and a generated digit history.

Only NumPy is required. The output alphabet is the digits 0 to 9 and newline
(index 10). No arithmetic oracle, tokenization library or checkpoint is used.
"""
import argparse
from pathlib import Path
import numpy as np

SITES = (7, 8, 10, 11)
DEFAULT = ("11T", "10U", "11U", "7R")
SLOTS = {"7R": (0, -1), "8R": (1, -1), "10U": (2, -3), "11U": (3, -3), "11T": (3, -4)}
UPPER = {18: (12,), 19: (3,), 22: (0, 3, 4, 6)}
ROOT = Path(__file__).resolve().parent


def load(path=None):
    path = Path(path) if path else ROOT/"data"/"decoder_original.npz"
    with np.load(path, allow_pickle=False) as f:
        return Decoder({k: f[k] for k in f.files})


def rms(x, gain):
    return x * (gain / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1.e-6))


def silu(x):
    return x*np.exp(-np.logaddexp(0., -x))


def rotate(x, co, si):
    u, v = np.split(x, 2, axis=-1)
    return x*co + np.concatenate([-v, u], axis=-1)*si


def chars(seq):
    text = ""
    for j in seq:
        if j == 10:
            return text+"\n"
        if not 0 <= j < 10:
            raise ValueError("Expected a digit or the newline index")
        text += str(int(j))
    return text


class Decoder:
    def __init__(self, weights):
        self.w = weights
        if "version" in weights and int(weights["version"]) != 1:
            raise ValueError("Unknown decoder version")
        if weights["digit"].shape != (11, 896):
            raise ValueError("Expected 11 readout rows of width 896")

    def initial(self, n, b, t, history, reads, left, record=None):
        """The contribution replacing the old attention sums, head by head."""
        w = self.w
        tag = str(t)
        x = w["neutral"+tag][history]
        z = w["head"+tag][history]
        q = w["query"+tag][history]
        logz = w["logz"+tag][history]
        probs = w["prob"+tag][history]
        denominator = np.ones_like(logz)
        numerator = np.zeros_like(z)
        for j, (name, (h, pos)) in enumerate(SLOTS.items()):
            if name not in reads:
                continue
            table, idx = {"T": ("T", n//10-1), "U": (left, n-10), "R": ("R", b-1)}[name[-1]]
            key, value = w[table if table != "digit" else "unit_bank"][:, idx]
            v0 = w["fixed_v"][pos]
            old = probs[:, j:j+1]
            new = np.exp((q[:, h]*key).sum(1, keepdims=True)/8.0-logz[:, h:h+1])
            numerator[:, h] += new*(value-z[:, h])-old*(v0-z[:, h])
            denominator[:, h:h+1] += new-old
        assert np.min(denominator) > 0
        dz = numerator/denominator[..., None]
        change = dz.reshape(len(n), -1) @ w["write16"]
        if record is not None:
            record("heads16", t, dz)
            record("writes16", t, change)
        return x + change

    def attention(self, i, x, t, past, omit):
        """Fixed pre-equals cache plus live current and previous answers."""
        w = self.w
        k = str(i)
        if i not in UPPER:
            return w["background"+k][t]
        y = rms(x, w["anorm"+k])

        def project(s):
            h = y@w[s+"weight"+k]+w[s+"bias"+k]
            return h.reshape(len(y), -1, 64)
        co, si = w["cos"][t], w["sin"][t]
        query = rotate(project("q"), co, si)
        key = rotate(project("k"), co, si)
        value = project("v")
        heads = w["groups"+k]
        kv = np.stack([key[:, heads], value[:, heads]])[..., None, :]
        past.setdefault(i, []).append(kv)
        full = w["prefix"+k]
        prompt = np.broadcast_to(full[:, None], (2, len(y), *full.shape[1:]))
        keys, values = np.concatenate([prompt, *past[i]], axis=-2)
        scores = (query[:, :, None]*keys).sum(-1)/8.
        p = np.exp(scores-scores.max(-1, keepdims=True))
        out = ((p/p.sum(-1, keepdims=True))[..., None]*values).sum(-2)
        for j, head in enumerate(UPPER[i]):
            if (i, head) in omit:
                out[:, j] = w["disabled"+k][t, j]
        return w["background"+k][t]+out.reshape(len(x), -1)@w["output"+k]

    def mlp(self, i, x, t, omit, mode, raw, disabled, record):
        w = self.w
        k = str(i)
        if i in omit:
            return w["mean"+k][t]
        normed = rms(x, w["mnorm"+k])
        gate = normed@w["gate"+k]
        up = normed@w["up"+k]
        channel = silu(gate)*up
        if mode != "exact":
            g0, u0 = w["g0"+k][t], w["u0"+k][t]
            if mode == "drop":
                channel -= (silu(gate)-silu(g0))*(up-u0)
            elif mode == "linear":
                sig = 1./(1.+np.exp(-g0))
                slope = sig*(1.+g0*(1.-sig))
                channel = (gate-g0)*slope*u0 + silu(g0)*up
            else:
                raise ValueError("Unknown approximation")
        if i in disabled:
            select = np.isin(w["channels"+k], disabled[i])
            channel[:, select] = w["a0"+k][t, select]
        if record is not None:
            record("gate"+k, t, gate)
            record("up"+k, t, up)
            record("channel"+k, t, channel)
        if "a0"+k in w:
            delta = channel-w["a0"+k][t]
            return w["mean"+k][t] + delta@w[("raw" if raw else "down")+k]
        return channel@w["down"+k]

    def generate(self, n, b, *, reads=DEFAULT, left="pair", omit_heads=(), omit=(), mode="exact",
                 raw=False, disabled=None, record=None, force=None, use_last=False):
        n, b = np.broadcast_arrays(np.asarray(n), np.asarray(b))
        if not all(np.issubdtype(t.dtype, np.integer) for t in (n, b)):
            raise ValueError("Expected integer inputs")
        if not n.size or np.any((n < 10)|(n > 99)|(b < 1)|(b > 9)):
            raise ValueError("The decoder expects 10 to 99 on the left and 1 to 9 on the right")
        if left not in ("pair", "digit") or not set(reads).issubset(SLOTS):
            raise ValueError("Unknown read")
        n, b = n.astype(int).ravel(), b.astype(int).ravel()
        if force is not None:
            force = np.asarray(force)
            if force.shape != (len(n), 4) or np.any((force < 0)|(force > 10)):
                raise ValueError("Explicit histories require a four-token row for each input")
        past, digits, logits = {}, [], []
        history = np.zeros_like(n)
        for t in range(4):
            idx = history % 10 if use_last else history
            x = self.initial(n, b, t, idx, reads, left, record)
            if record is not None:
                record("initial", t, x)
            for i in range(16, 24):
                if i > 16:
                    x = x+self.attention(i, x, t, past, omit_heads)
                update = self.mlp(i, x, t, omit, mode, raw, disabled or {}, record)
                if record is not None:
                    record("mlp"+str(i), t, update)
                x = x+update
            out = rms(x, self.w["final"])
            if record is not None:
                record("output", t, out)
            z = out@self.w["digit"].T
            token = z.argmax(1)
            digits.append(token)
            logits.append(z)
            prev = token if force is None else force[:, t]
            # Later positions on a terminated row are discarded when scoring.
            history = 10*history+np.where(prev == 10, 0, prev)
        return np.stack(digits, axis=1), np.stack(logits, axis=1)

    def answer(self, n, b, **kwargs):
        return [chars(z) for z in self.generate(n, b, **kwargs)[0]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=int)
    p.add_argument("right", type=int)
    p.add_argument("--file", type=Path)
    p.add_argument("--remove", choices=list(SLOTS), action="append", default=[])
    p.add_argument("--add-h8", action="store_true", help="Also let H8 read the right operand.")
    p.add_argument("--no-correction", action="store_true")
    p.add_argument("--omit-mlp", type=int, choices=range(16, 24), action="append", default=[],
                   help="Replace that MLP write by its position-dependent mean.")
    p.add_argument("--hold-3533", action="store_true", help="Hold the M22 tens channel at its step mean.")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    active = tuple(k for k in (*DEFAULT, *(("8R",) if a.add_h8 else ())) if k not in a.remove)
    model = load(a.file)
    steps = {}
    def inspect(key, step, x):
        if key in ("heads16", "mlp20", "channel22"):
            steps[step, key] = x[0]
    cuts = {22: [3533]} if a.hold_3533 else {}
    tok, scores = model.generate(a.left, a.right, reads=active, raw=a.no_correction,
                                 omit=a.omit_mlp, disabled=cuts, record=inspect if a.trace else None)
    print("Generated", repr(chars(tok[0])))
    if a.trace:
        print("Requested reads", " ".join(active) or "none")
        history = ""
        for j, winner in enumerate(tok[0]):
            best = scores[0, j]
            alt = np.argsort(-best)
            print("After", repr(history), "chose", repr(chars([winner])), "next", repr(chars([alt[1]])),
                  "logit gap", round(float(best[alt[0]]-best[alt[1]]), 3))
            heads = np.linalg.norm(steps[j, "heads16"], axis=1)
            response = steps.get((j, "channel22"))
            k = np.flatnonzero(model.w["channels22"] == 3533)
            def fmt(v):
                return f"{v:.4f}"
            print("  Head changes", " ".join(f"H{h}={fmt(val)}" for h, val in zip(SITES, heads)))
            print("  M20 write norm", fmt(np.linalg.norm(steps[j, "mlp20"])),
                  "M22 channel 3533", fmt(response[k.item()]) if response is not None and k.size else "omitted")
            if winner == 10:
                break
            history += str(winner)


if __name__ == "__main__":
    main()
