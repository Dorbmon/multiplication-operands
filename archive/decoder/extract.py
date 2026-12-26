"""Eliminate the lower model and the positions before '=' from the decoder."""
from pathlib import Path

import numpy as np
from safetensors import safe_open

from decode import Decoder, SITES, SLOTS, rms, rotate
from settings import DATA, HEADS, LEVELS, snapshot


def weights():
    info = snapshot("reference_original")["meta"]
    loc = Path.home()/".cache/huggingface/hub"/("models--"+info["model"].replace("/", "--"))
    with safe_open(loc/"snapshots"/info["revision"]/"model.safetensors", framework="pt", device="cpu") as f:
        assert f.get_slice("model.embed_tokens.weight").get_shape() == [151936, 896]
        def w(k):
            t = f.get_tensor("model."+k)
            return t.float().numpy().astype(float)
        a = {"final": w("norm.weight")}
        cols = [*range(15, 25), 198]
        a["digit"] = f.get_tensor("model.embed_tokens.weight")[cols].float().numpy().astype(float)
        for i in LEVELS:
            k = str(i)
            p = "layers."+k+"."
            a["mnorm"+k] = w(p+"post_attention_layernorm.weight")
            for op in ("gate", "up", "down"):
                a[op+k] = np.ascontiguousarray(w(p+"mlp."+op+"_proj.weight").T)
            a["output"+k] = np.ascontiguousarray(w(p+"self_attn.o_proj.weight").T)
            if i != 16 and i not in HEADS:
                continue
            a["anorm"+k] = w(p+"input_layernorm.weight")
            for op in "qkv":
                for term in ("weight", "bias"):
                    t = w(p+"self_attn."+op+"_proj."+term)
                    a[op+term+k] = np.ascontiguousarray(t.T)
    return a, loc/"snapshots"/info["revision"]/"model.safetensors"


def load_bank(tag):
    with np.load(DATA/("constants_"+tag+".npz"), allow_pickle=False) as f:
        b = {k: f[k].astype(float) for k in f.files}
    assert b["base"].shape == (8, 2, 2, len(snapshot("reference_"+tag)["prefix"])+4, 64)
    assert b["cos"].shape == b["sin"].shape == (1, 4, 64)
    return b


class First:
    """Explicit attention with the full set of query heads of B16."""
    def __init__(self, w, bank):
        self.w = w
        self.bank = bank
        self.prefix = bank["base"][0]
        self.group = np.arange(14)//7
        self.caches = []
        self.states = []
        for t in range(4):
            x = bank["history"+str(t)]
            size = len(x)
            assert x.shape == (10**t, 896)
            z = rms(x, w["anorm16"])
            def project(p):
                ret = z@w[p+"weight16"]+w[p+"bias16"]
                return ret.reshape(size, -1, 64)
            co, si = (bank[s][0, t] for s in ("cos", "sin"))
            q = rotate(project("q"), co, si)
            v = np.stack([rotate(project("k"), co, si), project("v")])
            self.caches.append(v[:, :, self.group])
            self.states.append((x, q))

    def explicit(self, t, h, n=None, b=None, reads=(), left="pair"):
        size = len(h)
        x, q = (v[h] for v in self.states[t])
        head = self.prefix[:, self.group]
        entries = np.broadcast_to(head[:, None], (2, size, *head.shape[1:]))
        frames = [self.caches[j][:, h//(10**(t-j))] for j in range(t+1)]
        kv = np.concatenate([entries, np.stack(frames, axis=-2)], axis=-2)
        for read in reads:
            name, site = read[:-1], read[-1]
            source, off, choice = {
                "T": ("T", -4, n//10-1), "U": (left, -3, n-10), "R": ("R", -1, b-1)
            }[site]
            kv[:, :, int(name), head.shape[-2]+off] = self.bank[source][0][:, choice, int(name)//7]
        score = np.sum(q[:, :, None]*kv[0], axis=3)/8.
        maximum = score.max(-1, keepdims=True)
        logz = maximum+np.log(np.exp(score-maximum).sum(-1, keepdims=True))
        p = np.exp(score-logz)
        a = np.sum(p[..., None]*kv[1], axis=2)
        out = x+a.reshape(size, -1)@self.w["output16"]
        return out, a, q, p, logz[..., 0]

    def constants(self):
        w = {}
        cols = np.array([i*64+j for i in SITES for j in range(64)])
        w["write16"] = self.w["output16"][cols]
        for t in range(4):
            k = str(t)
            x, a, q, p, d = self.explicit(t, np.arange(10**t))
            w["neutral"+k] = x
            w["head"+k] = a[:, SITES]
            w["query"+k] = q[:, SITES]
            w["logz"+k] = d[:, SITES]
            w["prob"+k] = np.column_stack([p[:, SITES[h], self.prefix.shape[2]+pos]
                                           for h, pos in SLOTS.values()])
        w["fixed_v"] = self.prefix[1, 1]
        for table in ("T", "R", "pair", "digit"):
            w[table if table != "digit" else "unit_bank"] = self.bank[table][0, :, :, 1]
        return w


def pack(w, bank):
    early = First(w, bank)
    d = early.constants()
    d.update(version=np.array(1), final=w["final"], digit=w["digit"],
             cos=bank["cos"][0], sin=bank["sin"][0])
    for i in LEVELS[1:]:
        k = str(i)
        enabled = HEADS.get(i, ())
        flat = np.array([h*64+t for h in enabled for t in range(64)], dtype=int)
        mean = bank["neutral"+k].copy()
        if enabled:
            group = np.asarray(enabled)//7
            active, index = np.unique(group, return_inverse=True)
            kv_cols = np.array([h*64+t for h in active for t in range(64)])
            d["anorm"+k] = w["anorm"+k]
            d["groups"+k] = index
            d["prefix"+k] = bank["base"][i-16][:, group]
            d["output"+k] = w["output"+k][flat]
            for var, columns in (("q", flat), ("k", kv_cols), ("v", kv_cols)):
                for term in ("weight", "bias"):
                    key = var+term+k
                    d[key] = np.ascontiguousarray(w[key][..., columns])
            d["disabled"+k] = mean[:, enabled]
            mean[:, enabled] = 0
        d["background"+k] = mean.reshape(4, -1)@w["output"+k]
    return d, early


def verify_first(d, early, rows, histories):
    n, b = np.asarray(rows).T
    model = Decoder(d)
    history = np.zeros_like(n)
    checks = []
    for t in range(4):
        for reads in ((), ("7R",), ("8R",), ("10U", "11U", "11T", "7R"), tuple(SLOTS)):
            expected = early.explicit(t, history, n, b, reads)[0]
            actual = model.initial(n, b, t, history, reads, "pair")
            checks.append(float(np.abs(expected-actual).max()))
        history = 10*history + np.where(histories[:, t] < 10, histories[:, t], 0)
    assert max(checks) < 1.e-10
    return checks
