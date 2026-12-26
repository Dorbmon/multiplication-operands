"""Greedy calculation and causal edits in Qwen2.5-0.5B, using only NumPy."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from upper_cpu import default_weights, mlp, norm, read_weights, readable, rotate

PREFIX = "23*4=92\n67*5=335\n"
PAIR = (7, 8)
REST = tuple(h for h in range(14) if h not in PAIR)
GROUP = np.arange(14) // 7
STEPS = 4


def encode(prompt):
    symbols = dict(zip("0123456789*=\n", (*range(15, 25), 9, 28, 198)))
    return [symbols[x] for x in prompt]


def show(ids):
    return "".join(readable(int(t)) for t in ids)


def grouped(q, k, v):
    """Attend to the filled prefix and current token with two groups of seven."""
    z = q.reshape(-1, 2, 7, 64) @ k.swapaxes(-2, -1) * np.float32(0.125)
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return (p @ v).reshape(len(q), 14, 64), p.reshape(len(q), 14, -1)


@dataclass
class Change:
    # A residual change applies at both R and E during prefill, never afterwards.
    delta: dict | None = None
    copy16: dict | None = None
    write0: np.ndarray | None = None
    heads: tuple = PAIR
    values: np.ndarray | None = None
    later: bool = False
    m20: str = ""


class Full:
    """The original model from the embedding table to the tied readout."""

    def __init__(self, path, prefix=PREFIX):
        weights = read_weights(path, first_layer=0)
        self.embed = weights["embed_tokens.weight"]
        self.gain = weights["norm.weight"]
        self.layers = []
        for z in range(24):
            name = f"layers.{z}."
            self.layers.append({key[len(name):]: v for key, v in weights.items()
                                if key.startswith(name)})
        self.set_prefix(prefix)

    def set_prefix(self, prefix):
        self.prefix = encode(prefix)
        self.capacity = max(32, len(self.prefix) + 9)
        inv = 1 / (np.float32(1e6) ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
        phi = np.arange(self.capacity, dtype=np.float32)[:, None] * np.tile(inv, 2)
        self.cs = list(zip(np.cos(phi), np.sin(phi)))
        self.fixed = self.allocate(1)
        for i, token in enumerate(self.prefix):
            self.step(self.fixed, i, np.array([token]))

    def allocate(self, batch):
        return np.empty((24, 2, batch, 2, self.capacity, 64), dtype=np.float32)

    def step(self, cache, pos, ids, *, r=None, edit=None, record=None, path=None):
        """Process one token. Only scalar source terms at chosen receivers change."""
        x = self.embed[ids]
        m = len(ids)
        boundary = r is not None and r <= pos <= r + 1
        branch = bool(edit and edit.m20)
        n = m // 2 if branch else m
        if branch:
            assert m == n * 2 and pos > r
        for z, w in enumerate(self.layers):
            y = norm(x, w["input_layernorm.weight"])

            def project(key, y=y, w=w):
                name = "self_attn." + key + "_proj."
                return (y @ w[name+"weight"].T + w[name+"bias"]).reshape(m, -1, 64)

            q = rotate(project("q"), *self.cs[pos])
            cache[z, 0, :, :, pos] = rotate(project("k"), *self.cs[pos])
            cache[z, 1, :, :, pos] = project("v")
            h, prob = grouped(q, *cache[z, :, :, :, :pos+1])
            if path is not None:
                h = path.head(z, pos, q, cache, h)
            if z == 16 and edit and edit.values is not None and pos > r + int(edit.later):
                # Only the branch with the changed read uses the supplied value.
                side = slice(n, m) if edit.m20 in ("only", "direct") else slice(0, n)
                hh = list(edit.heads)
                diff = edit.values - cache[z, 1, side, :, r]
                h[side, hh] += prob[side, hh, r, None] * diff[:, GROUP[hh]]
            a = h.reshape(m, 896) @ w["self_attn.o_proj.weight"].T
            x = x + a
            if z == 16:
                if branch:
                    change16 = a[n:] - a[:n]  # shadow minus output branch
                if record is not None and boundary:
                    record["A", pos-r] = x
                    if pos == r:
                        record["v"] = cache[z, 1, :, :, pos].copy()
                if boundary and edit and edit.delta and "A" in edit.delta:
                    x = x + edit.delta["A"][pos-r]
            u = x
            if z == 20 and branch:
                # Reroute only the MLP input. Its residual skip stays in its own run.
                u = x.copy()
                if edit.m20 in ("only", "block"):
                    u[:n] = x[n:]
                else:
                    assert edit.m20 in ("direct", "subtract")
                    u[:n] += change16
            write, _ = mlp(norm(u, w["post_attention_layernorm.weight"]), w)
            if path is not None:
                write = path.mlp(z, pos, w, u, write)
            if z == 0 and pos == r:
                if record is not None:
                    record["M0"] = write
                if edit and edit.write0 is not None:
                    write = edit.write0
            x = x + write
            if boundary and z in (15, 16):
                if record is not None:
                    record[str(z), pos-r] = x
                if edit and edit.delta and str(z) in edit.delta:
                    x = x + edit.delta[str(z)][pos-r]
                if edit and edit.copy16 and z == 16:
                    x = edit.copy16["16", pos-r]
        return x[:n]

    def prompt(self, facts):
        inputs = np.asarray([encode(f"{n}*{b}=") for n, b in facts])
        assert inputs.shape[1] in (4, 5)
        off = len(self.prefix)
        r = off + inputs.shape[1] - 2
        cache = self.allocate(len(facts))
        cache[..., :off, :] = self.fixed[..., :off, :]
        state = {}
        for pos, ids in enumerate(inputs.T, off):
            self.step(cache, pos, ids, r=r, record=state)
        return Prompt(self, r, inputs[:, -2], state, cache)


@dataclass
class Prompt:
    model: Full
    r: int
    right: np.ndarray
    state: dict
    cache: np.ndarray

    def select(self, rows):
        return Prompt(self.model, self.r, self.right[rows],
                      {k: x[rows] for k, x in self.state.items()},
                      self.cache.take(rows, axis=2))

    def run(self, edit=None, *, collect=None, inspect=None):
        """Four full-vocabulary argmaxes with no teacher input."""
        n = len(self.right)
        r = self.r
        cache = self.cache.copy()
        if edit and (edit.delta or edit.copy16 or edit.write0 is not None):
            assert not edit.m20
            self.model.step(cache, r, self.right, r=r, edit=edit, record=collect)
        if edit and edit.m20:
            cache = np.concatenate((cache, cache), axis=2)
        ids = np.full(n, 28)
        answer, gaps = [], []
        for pos in range(r+1, r+1+STEPS):
            if edit and edit.m20:
                ids = np.tile(ids, 2)
            last = self.model.step(cache, pos, ids, r=r, edit=edit, record=collect)
            logits = norm(last, self.model.gain) @ self.model.embed.T
            assert logits.dtype == np.float32 and np.isfinite(logits).all()
            if inspect is not None:
                inspect.append(logits.copy())
            ids = logits.argmax(-1)
            top = logits[np.arange(n), ids].copy()
            logits[np.arange(n), ids] = -np.inf
            answer.append(ids)
            gaps.append(top - logits.max(-1))
        return np.stack(answer, 1), np.stack(gaps, 1)


def natural(dst, source, include_late=True):
    """Read swaps and two-branch comparisons with a shared output history."""
    v = source["v"]
    yield "clean", dst.run()
    for name, heads in (("7", (7,)), ("8", (8,)), ("78", PAIR), ("other", REST)):
        yield name, dst.run(Change(values=v, heads=heads))
    if include_late:
        yield "post16", dst.run(Change(copy16=source))
        yield "post16_later78", dst.run(Change(copy16=source, values=v, later=True))
    yield "M0", dst.run(Change(write0=source["M0"]))
    yield "M0_block", dst.run(Change(write0=source["M0"], values=dst.state["v"]))
    for name in ("block", "only", "direct", "subtract"):
        yield name, dst.run(Change(values=v, m20=name))


def timing(dst, donor, local):
    """Inject the very same difference on either side of attention in block 16."""
    delta = {z: [donor[z, p] - local[z, p] for p in (0, 1)] for z in ("15", "A", "16")}
    yield "clean", dst.run()
    early = {}
    yield "15", dst.run(Change(delta={"15": delta["15"]}), collect=early)
    for z in ("A", "16"):
        yield z, dst.run(Change(delta={z: delta[z]}))
        delay = {z: delta["15"]}
        yield "delay"+z, dst.run(Change(delta=delay))
        yield "recover"+z, dst.run(Change(delta=delay, values=early["v"]))
    for name, heads in (("7", (7,)), ("8", (8,)), ("78", PAIR)):
        yield "restore"+name, dst.run(Change(delta={"15": delta["15"]},
                                            values=dst.state["v"], heads=heads))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=int)
    p.add_argument("multiplier", type=int)
    p.add_argument("source_left", type=int)
    p.add_argument("source_multiplier", type=int)
    p.add_argument("--timing", action="store_true", help="Use a one-digit source")
    p.add_argument("--weights", type=Path, default=default_weights())
    a = p.parse_args()
    if (not 10 <= a.left <= 99 or not 1 <= a.multiplier <= 9
            or not 1 <= a.source_multiplier <= 9
            or not (1 <= a.source_left <= 9 if a.timing else 10 <= a.source_left <= 99)):
        p.error("Use two-digit left numbers, one-digit positive multipliers and a "
                "one-digit positive source left number for --timing.")
    model = Full(a.weights)
    dst = model.prompt([(a.left, a.multiplier)])
    src = model.prompt([(a.source_left, a.source_multiplier)])
    print("Common prefix", repr(PREFIX))
    print("Receiver", f"{a.left}*{a.multiplier}=")
    print("Source", f"{a.source_left}*{a.source_multiplier}=" + show(src.run()[0][0]))
    if a.timing:
        local = model.prompt([(a.left//10, a.multiplier)])
        print("Reference", f"{a.left//10}*{a.multiplier}=" + show(local.run()[0][0]))
        rows = timing(dst, src.state, local.state)
    else:
        rows = natural(dst, src.state, include_late=a.left == a.source_left)
    print(f"{'Condition':18} {'Output':20} Top-two logit gaps")
    for name, (ids, gaps) in rows:
        print(f"{name:18} {show(ids[0]):20}", " ".join(f"{x:7.3f}" for x in gaps[0]))


if __name__ == "__main__":
    main()
