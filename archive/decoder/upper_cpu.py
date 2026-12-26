"""Float32 replay of blocks 16..23 with a fixed background and separate operand reads.

The only model inputs at runtime are (left, multiplier), the exported constant
bank and the original Qwen2.5-0.5B weights. No equation or desired result is fed
to these blocks. This executable has no dependency on the GPU implementation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DIGEST = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
GROUP = np.arange(14) // 7
FOUR = ("11T", "10U", "11U", "7R")
ALL = tuple(str(h) + p for p in "TUR" for h in range(14))
READS = {
    "four": FOUR,
    "all": ALL,
    "rest": tuple(e for e in ALL if e not in FOUR),
    **{"without_" + r: tuple(e for e in FOUR if e != r) for r in FOUR},
    "add_8R": FOUR + ("8R",),
    "keys": FOUR,
    "values": FOUR,
    "recent": FOUR,
    "digit": FOUR,
}
BANK = HERE / "data"


def default_weights():
    base = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", base / "hub"))
    path = hub / "models--Qwen--Qwen2.5-0.5B" / "snapshots" / REV / "model.safetensors"
    return Path(os.environ.get("Q25_WEIGHTS", path)).expanduser()


def read_weights(path, first_layer=16):
    """Read only the known BF16 tensors in this specific, hash-checked file."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Supply --weights for Qwen/Qwen2.5-0.5B at {REV} (looked in {path})"
        )
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            digest.update(data)
        if digest.hexdigest() != DIGEST:
            raise ValueError(f"The checkpoint SHA-256 must be {DIGEST}")
        f.seek(0)
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    result = {}
    for name, entry in header.items():
        if name not in ("model.norm.weight", "model.embed_tokens.weight") and (
            not name.startswith("model.layers.") or int(name.split(".")[2]) < first_layer
        ):
            continue
        start, end = entry["data_offsets"]
        assert entry["dtype"] == "BF16" and end - start == 2 * np.prod(entry["shape"])
        w = np.memmap(
            path,
            dtype="<u2",
            mode="r",
            offset=8 + size + start,
            shape=tuple(entry["shape"]),
        )
        u = w.astype(np.uint32)
        u <<= 16
        result[name[6:]] = u.view(np.float32)
    assert result["embed_tokens.weight"].shape == (151936, 896)
    return result


def norm(x, gain):
    return (
        x
        * (
            np.float32(1)
            / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6))
        )
        * gain
    )


def rotate(x, cos, sin):
    a, b = np.split(x, 2, axis=-1)
    return x * cos + np.concatenate((-b, a), axis=-1) * sin


def attention(query, key, value):
    # (batch, head, 64) against (batch, head, token, 64)
    logits = np.einsum("bhk,bhtk->bht", query, key) * np.float32(0.125)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bht,bhtk->bhk", p, value), p


def mlp(x, weights):
    g = x @ weights["mlp.gate_proj.weight"].T
    up = x @ weights["mlp.up_proj.weight"].T
    with np.errstate(over="ignore"):
        act = (g / (1 + np.exp(-g))) * up
    return act @ weights["mlp.down_proj.weight"].T, act


def readable(token):
    if token == 198:
        return r"\n"
    return str(token - 15) if 15 <= token <= 24 else f"<{token}>"


class Upper:
    def __init__(self, weights, prompt="original"):
        with np.load(BANK / ("constants_" + prompt + ".npz"), allow_pickle=False) as f:
            self.a = {k: f[k] for k in f.files if not k.startswith("neutral")}
        assert self.a["base"].shape == (8, 2, 2, 21 if prompt == "original" else 30, 64)
        self.out = weights["embed_tokens.weight"].T
        self.norm = weights["norm.weight"]
        self.layers = []
        for i in range(16, 24):
            name = f"layers.{i}."
            self.layers.append(
                {
                    k.removeprefix(name): t
                    for k, t in weights.items()
                    if k.startswith(name)
                }
            )

    def prefix(self, left, right, choice):
        """Only block 16 can read any of these inputs. Earlier prompt positions are fixed."""
        a = self.a
        x = a["base"][0][:, GROUP]  # 2 x 14 x tokens x 64
        prefix = np.broadcast_to(x[:, None], (2, len(left), *x.shape[1:])).copy()
        loc = {
            "T": (-4, "T", left // 10 - 1),
            "U": (-3, "digit" if choice == "digit" else "pair", left - 10),
            "R": (-1, "R", right - 1),
        }
        for edge in READS[choice]:
            h = int(edge[:-1])
            pos, table, index = loc[edge[-1]]
            for k, role in enumerate(("keys", "values")):
                if choice in ("keys", "values") and choice != role:
                    continue
                prefix[k, :, h, pos] = a[table][0, k, index, GROUP[h]]
        return prefix

    def generate(self, rows, choice="four", right_at=None, omit=None, trace=False):
        """Return four argmax tokens and the corresponding top-two logit gaps per row."""
        left, right = np.asarray(rows, dtype=np.int64).T
        if not ((left >= 10) & (left <= 99) & (right >= 1) & (right <= 9)).all():
            raise ValueError("Use left inputs 10..99 and multipliers 1..9")
        if right_at is not None and (
            len(right_at) != 4 or not all(1 <= i <= 9 for i in right_at)
        ):
            raise ValueError("Set --right-at to four digits in 1..9")
        batch = len(left)
        a = self.a
        prefix = self.prefix(left, right, choice)
        # Allocate once. Only filled positions are visible at each step.
        border = prefix.shape[-2]
        past = np.empty((8, 2, batch, 14, border + 4, 64), dtype=np.float32)
        past[0, :, :, :, :border] = prefix
        for z in range(1, 8):
            past[z, :, :, :, :border] = a["base"][z][:, None, GROUP]
        idx = np.zeros(batch, dtype=int)
        ids, gaps = [], []
        for t in range(4):
            if right_at is not None:
                prefix = self.prefix(left, np.full(batch, right_at[t]), choice)
                past[0, :, :, :, :border] = prefix
            x = (
                a["token" + str(t)][idx % 10]
                if choice == "recent"
                else a["history" + str(t)][idx]
            )
            pos = border + t
            for z, w in enumerate(self.layers):
                y = norm(x, w["input_layernorm.weight"])

                def proj(name, y=y, w=w):
                    p = "self_attn." + name + "_proj."
                    return (y @ w[p + "weight"].T + w[p + "bias"]).reshape(
                        batch, -1, 64
                    )

                cs = a["cos"][0, t], a["sin"][0, t]
                q = rotate(proj("q"), *cs)
                past[z, 0, :, :, pos] = rotate(proj("k"), *cs)[:, GROUP]
                past[z, 1, :, :, pos] = proj("v")[:, GROUP]
                h, attn = attention(q, *past[z, :, :, :, : pos + 1])
                x = x + h.reshape(batch, 896) @ w["self_attn.o_proj.weight"].T
                write, act = mlp(norm(x, w["post_attention_layernorm.weight"]), w)
                if trace and z == 0:
                    strengths = "  ".join(
                        f"{e}={attn[0, int(e[:-1]), border + {'T': -4, 'U': -3, 'R': -1}[e[-1]]]:.3f}"
                        for e in (*FOUR, "8R")
                    )
                if trace and z == 4:
                    m20 = np.linalg.norm(write[0])
                if trace and z == 6:
                    unit = act[0, 3533]
                if z + 16 != omit:
                    x = x + write
            logits = norm(x, self.norm) @ self.out
            assert logits.dtype == np.float32 and np.isfinite(logits).all()
            token = logits.argmax(-1)
            win = logits[np.arange(batch), token].copy()
            logits[np.arange(batch), token] = -np.inf
            gap = win - logits.max(-1)
            ids.append(token)
            gaps.append(gap)
            idx = idx * 10 + np.where((token >= 15) & (token <= 24), token - 15, 0)
            if trace:
                print(
                    f"{t}  {readable(token[0]):>5s}  {readable(logits[0].argmax()):>5s}  "
                    f"{gap[0]:6.3f}  {strengths}  {m20:7.3f}  {unit:8.3f}"
                )
        return np.stack(ids, axis=1), np.stack(gaps, axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=int)
    p.add_argument("right", type=int)
    p.add_argument("--weights", type=Path, default=default_weights())
    p.add_argument("--prompt", choices=["original", "new"], default="original")
    p.add_argument("--reads", choices=list(READS), default="four")
    p.add_argument(
        "--right-at",
        metavar="DIGITS",
        help="supply a different multiplier at each step, e.g. 3666",
    )
    p.add_argument(
        "--omit-mlp",
        type=int,
        choices=range(16, 24),
        help="replace one whole MLP write by zero",
    )
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if args.right_at and (
        len(args.right_at) != 4 or set(args.right_at) - set("123456789")
    ):
        p.error("--right-at requires four digits in 1..9")
    model = Upper(read_weights(args.weights), args.prompt)
    if args.trace:
        print(
            "t    top     2nd     gap  block 16 attention probabilities (active or fixed)  ||M20||  M22:3533"
        )
    x, _ = model.generate(
        [[args.left, args.right]],
        args.reads,
        [int(i) for i in args.right_at] if args.right_at is not None else None,
        args.omit_mlp,
        args.trace,
    )
    seq = x[0].tolist()
    if 198 in seq:
        seq = seq[: seq.index(198) + 1]
    print("".join(map(readable, seq)))


if __name__ == "__main__":
    main()
