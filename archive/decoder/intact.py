"""Intervene after all M22 activations inside the original Qwen2.5-0.5B."""
import base64
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from settings import ROOT, DATA, TAGS, development, test, snapshot, write
sys.path.insert(0, str(ROOT))
from recent.batches import Resume
sys.path.insert(0, str(ROOT/"circuit"))
from engine import Batch, Model, metadata

CELL = 3533
FOUR = (0, 3, 4, 6)
HEADS = {"four": FOUR, "three": (0, 4, 6),
         "rest": tuple(j for j in range(14) if j not in FOUR), "all": tuple(range(14))}
WIDTH = 4864
LEVELS = ("restore", "take", "mean")
BS = 77


def dev_centers(s):
    data = []
    rows = development()
    for a in range(0, len(rows), BS):
        b = Batch(s, rows[a:a+BS])
        def read(q, add):
            if q.i == 1:
                def observe(m, args):
                    past = b.past.layers[22]
                    data.append(dict(heads=args[0].view(-1, 14, 64).clone(),
                                     keys=past.keys[:, :, b.r+1].clone(),
                                     values=past.values[:, :, b.r+1].clone()))
                def mlp(m, args):
                    data[-1]["channels"] = args[0][:, 0].clone()
                add(s.layers[22].self_attn.o_proj, observe, pre=True)
                add(s.layers[22].mlp.down_proj, mlp, pre=True)
        b.run(read, steps=2)
    means = {}
    for k in data[0]:
        parts = torch.cat([d[k] for d in data])
        assert len(parts) == 261
        means[k] = parts.float().mean(0).to(parts.dtype)
    return means


class Cache:
    """Only the prompt tokens at block 23 are reused across M22 changes."""
    def __init__(self, kv, factor):
        self.kv = [v.repeat(factor, 1, 1, 1) for v in kv]

    def update(self, k, v, layer_idx, cache_kwargs):
        assert layer_idx == 23 and k.shape[-2] == 1
        return tuple(torch.cat((x, y), dim=2) for x, y in zip(self.kv, (k, v)))


def sweep(s, b, original, supplied, indices, width):
    """Run the *actual* down projection, B23, normalization and LM head."""
    l = s.layers
    end = b.r+2
    cache = b.past.layers[23]
    kv = cache.keys[:, :, :end], cache.values[:, :, :end]
    x = original["incoming"]
    pos = torch.tensor([end], device=x.device)
    rope = s.m.model.rotary_emb(x, pos[None])
    n = x.size(0)
    packed = Cache(kv, width)
    # Pad the last pass with identity controls to keep the same kernels.
    changes = torch.tensor(indices+[-1]*((-len(indices)) % width), device=x.device)
    zbase = original["channels"]
    result = []
    checking = []
    for start in range(0, len(changes), width):
        which = changes[start:start+width]
        m = len(which)
        # The last two special ids stand for unchanged and all channels changed.
        selector = torch.arange(WIDTH, device=x.device)[None, :] == which[:, None]
        selector |= which[:, None] == WIDTH
        z = torch.where(selector[:, None], supplied[None], zbase[None]).reshape(m*n, 1, WIDTH)
        edited = x.repeat(m, 1, 1)+l[22].mlp.down_proj(z)
        past = packed if m == width else Cache(kv, m)
        h = l[23](edited, past_key_values=past, position_embeddings=rope, use_cache=True,
                  position_ids=pos[None], cache_position=pos, attention_mask=None)
        scores = s.m.lm_head(s.m.model.norm(h))[:, 0]
        assert scores.size(-1) == 151936
        result.append(scores.argmax(-1).view(m, n))
        if start == 0:
            checking.append(scores[:, 15:25].view(m, n, 10)[:3].clone())
        del scores
    joined = torch.cat(result)
    assert torch.all(joined[len(indices):] == joined[0])
    return joined[:len(indices)], checking[0]


def encode(ids):
    a = np.ascontiguousarray(ids.cpu().numpy(), dtype="<i4")
    return base64.b64encode(a.tobytes()).decode("ascii")


class Runs:
    def __init__(self, model, means, rows):
        self.s = model
        self.centers = means
        self.b = Batch(model, rows)
        self.n = len(rows)
        self.out = {}

    def trial(self, name, heads=(), source=None, channels=None, how="one", entry=None):
        s = self.s
        t = self.b
        state = {}
        l = s.layers[22]
        def edit(q, add):
            if q.i != 1:
                return
            if entry is not None:
                # Temporary capture only. The next call rewinds the cache
                # to right before the right digit and redoes both R and E.
                memo = t.past.layers[22]
                for part in ("keys", "values"):
                    if entry not in (part, "kv", "self"):
                        continue
                    before = getattr(memo, part)
                    copy = before.clone()
                    value = before[:, :, t.r+1] if entry == "self" else self.centers[part]
                    copy[:, :, t.r+1] = value
                    setattr(memo, part, copy)
            def head(m, args):
                y = args[0].view(-1, 14, 64).clone()
                if heads:
                    other = source["heads"]
                    y[:, list(heads)] = (other[list(heads)] if other.ndim == 2 else other[:, list(heads)])
                state["heads"] = y
                return (y.view_as(args[0]),)
            def skip(m, args):
                state["incoming"] = args[0].clone()
            def mlp(m, args):
                z = args[0][:, 0].clone()
                if channels is not None:
                    ref = channels["channels"].expand_as(z)
                    if how == "one":
                        z[:, CELL] = ref[:, CELL]
                    elif how == "other":
                        ref = ref.clone()
                        ref[:, CELL] = z[:, CELL]
                        z = ref
                    elif how == "all":
                        z = ref.clone()
                    else:
                        raise ValueError(how)
                state["channels"] = z
                return (z[:, None],)
            add(l.self_attn.o_proj, head, pre=True)
            add(l.post_attention_layernorm, skip, pre=True)
            add(l.mlp.down_proj, mlp, pre=True)
        y, logits = t.run(edit, steps=2 if entry else 4, log=True)
        state["ids"] = y
        state["digit"] = logits[:, 1]
        if name:
            self.out[name] = dict(ids=y.tolist(), logits=state["digit"].tolist(),
                                  z=state["channels"][:, CELL].float().tolist())
        return state

    def compare(self):
        raw = self.b.run(steps=4, log=True)
        live = self.trial("native")
        assert torch.equal(raw[0], live["ids"]) and torch.equal(raw[1][:, 1], live["digit"])
        self.trial("mean", channels=self.centers)
        self.trial("mean_all", channels=self.centers, how="all")
        sham = self.trial(None, entry="self")
        assert torch.equal(live["heads"], sham["heads"])
        self.trial("identity", FOUR, sham, live)
        assert self.out["identity"] == self.out["native"]
        states = {"live": live}
        def group(tag, heads, background):
            change = self.trial(tag, heads, background)
            self.trial(tag+"_restore", heads, background, live)
            self.trial(tag+"_all", heads, background, live, "all")
            self.trial(tag+"_other", heads, background, live, "other")
            self.trial(tag+"_take", channels=change)
            states[tag] = change
        for label, heads in HEADS.items():
            group(label, heads, self.centers)
        self.trial("take_all", channels=states["four"], how="all")
        for part in ("keys", "values", "kv"):
            group(part, FOUR, self.trial(None, entry=part))
        assert all([row[0] for row in v["ids"]] == raw[0][:, 0].tolist() for v in self.out.values())
        return states

    def rank(self, width, pilot):
        states = self.compare()
        live, off = states["live"], states["four"]
        # The first three columns provide separate, matched batch-layout checks.
        labels = [-1, WIDTH, CELL]
        idx = list(range(WIDTH)) if not pilot else [0, CELL-1, CELL, CELL+1, WIDTH-1, *range(10, 10+max(0, width-8))]
        ranks = {}
        for key, base, donor, same, all_on, one in [
            ("restore", off, live, "four", "four_all", "four_restore"),
            ("take", live, off, "native", "take_all", "four_take"),
            ("mean", live, self.centers, "native", "mean_all", "mean"),
        ]:
            y, v = sweep(self.s, self.b, base, donor["channels"].expand_as(live["channels"]),
                         labels+idx, width)
            checks = {}
            for j, name in enumerate((same, all_on, one)):
                if name is None:
                    continue
                saved = self.out[name]
                a = torch.tensor(saved["ids"], device=y.device)[:, 1]
                l = torch.tensor(saved["logits"], device=v.device)
                checks[name] = dict(changed=int((a != y[j]).sum()),
                                    error=float((v[j].float()-l).abs().max()))
            assert torch.equal(y[2], y[3+idx.index(CELL)])
            ranks[key] = dict(checks=checks, ids=encode(y))
            print(key, checks, time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        return dict(branches=self.out, ranks=ranks)


@torch.inference_mode()
def main(width, tag, pilot=False):
    old = snapshot("reference_"+tag)
    s = Model(old["prefix"])
    assert old["meta"] == metadata()
    assert len(test()) == 7*BS and width >= 3
    means = dev_centers(s)
    rows = test()
    header = dict(meta=metadata(), width=width, bs=BS, tag=tag, prefix=s.prefix,
                  dev=development(), rows=rows, channel=CELL, heads=HEADS)
    state = dict(header, version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    resume = Resume("intact_"+tag+("_pilot" if pilot else ""), state, [])
    groups = []
    for i in range(0, BS if pilot else len(rows), BS):
        print("start", tag, i, time.ctime(), flush=True)
        groups.append(resume(str(i), lambda: Runs(s, means, rows[i:i+BS]).rank(width, pilot)))
    if pilot:
        print("pilot passed", flush=True)
    else:
        write("intact_"+tag, dict(header, groups=groups))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], "--pilot" in sys.argv)
