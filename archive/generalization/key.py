"""Qwen2.5 block 16. Hold the value fixed and decompose the effect of the key."""
import gzip
import hashlib
import json
import sys
import time

import torch
from key_plan import DATA, DIRECTIONS, HEADS, PANELS, ROOT, SETS, arms, rows
from batches import Resume
sys.path.insert(0, str(ROOT.parent/"circuit"))
from engine import Batch, Model, metadata, rotate_half


class Split:
    def __init__(self, s, bs):
        self.s, self.bs, self.names = s, bs, arms()
        self.pos = {name: i for i, name in enumerate(self.names)}
        self.n = len(self.names)
        # All inputs keep their own query at R. The independent key and value
        # maps index three extra unmodified examples of the same left input.
        origins, values, keys, alternate, parts = [], [], [], [], []
        for name in self.names:
            source, _, action = name.partition("_")
            t = self.pos[source]
            u = 1-t if source != "d" else t
            origins.append(t)
            alternate.append(u)
            values.append(t if not action or action.startswith("K") else 2)
            keys.append(self.pos[action[-1]] if action.startswith("K")
                        else u if action in ("key", "first") else t)
            group, _, term = action.partition("_")
            parts.append([term if j in SETS.get(group, ()) else "" for j in range(HEADS)])
        make = lambda x: torch.tensor(x, device="cuda")
        self.origins, self.values, self.keys, self.alt = map(make, [origins, values, keys, alternate])
        self.parts = {term: make([[k == term for k in row] for row in parts])[:, None, :, None]
                      for term in ("both", "right", "others", "left", "other")}
        self.first = make([self.pos[k+"_first"] for k in DIRECTIONS])
        self.later = make([self.pos[k+"_later"] for k in DIRECTIONS])
        self.old = make([self.pos[k+"_old"] for k in DIRECTIONS])
        self.changed = make([self.pos[k+"_key"] for k in DIRECTIONS])
        self.same = make([self.pos[k+"_unchanged"] for k in DIRECTIONS])

    def split(self, x):
        return x.unflatten(0, (self.n, self.bs))

    def choose(self, x, which):
        y = self.split(x.clone())
        assert y.shape[2] == 2
        data = y[:, :, 0]
        assert torch.equal(data, data[self.origins])
        if which is self.keys:
            assert torch.equal(data[self.same], data[self.old])
        data.copy_(data.index_select(0, which))
        return y.flatten(0, 1)

    def configure(self, b, add):
        att = b.layers[16].self_attn
        if b.i == 0:
            add(att.k_proj, lambda m, a, h: self.choose(h, self.keys))
            add(att.v_proj, lambda m, a, h: self.choose(h, self.values))
        elif b.i == 1:
            cached = self.split(b.past.layers[16].keys)[:, :, :, b.r]
            assert torch.equal(cached[self.first], cached[self.changed])
            assert torch.equal(cached[self.later], cached[self.old])
            cached[self.first] = cached[self.old]
            cached[self.later] = cached[self.changed]

        def rope(m, args, kwargs):
            self.rope = kwargs["position_embeddings"]

        def query(m, args, h):
            co, si = self.rope
            q = h.view(b.n, -1, HEADS, 64).transpose(1, 2)
            self.q = (q*co[:, None]+rotate_half(q)*si[:, None])[:, :, -1].float()

        def adjust(m, args):
            x = args[0].clone()
            out = self.split(x.view(b.n, -1, HEADS, 64))
            if b.i == 0:
                # The native R,E prefill uses both projections at R.
                # Restore the output at R, including the residual's future.
                out[:, :, 0] = out[:, :, 0].index_select(0, self.origins)
            cache = b.past.layers[16]
            k = cache.keys.index_select(1, b.group).float()
            v = cache.values.index_select(1, b.group).float()
            score = (self.q[:, :, None]@k.transpose(2, 3)).squeeze(2)*att.scaling
            right = score[:, :, b.r].clone()
            score[:, :, b.r] = -torch.inf
            lse = torch.logsumexp(score, 2)
            # R occupies r and the left digits r-4, r-3, r-2.
            weights = score.softmax(-1)
            left = slice(b.r-4, b.r-1)
            B = (weights[:, :, None]@v).squeeze(2)
            Bleft = (weights[:, :, None, left]@v[:, :, left]).squeeze(2)
            other = self.split(k[:, :, b.r]).index_select(0, self.alt).flatten(0, 1)
            swap = (self.q*other).sum(2)*att.scaling
            p, q = (right-lse).sigmoid(), (swap-lse).sigmoid()
            dv = (q-p)[:, :, None]
            primary = dv*v[:, :, b.r]
            other = -dv*B
            part_left = -dv*Bleft
            out_last = out[:, :, -1]
            if b.i == 0:
                # Save both directions, taking each measurement on the
                # corresponding old-key arm before the manual correction.
                manual = self.split(p[..., None]*v[:, :, b.r]+(1-p)[..., None]*B)[self.old]
                new = self.split(q[..., None]*v[:, :, b.r]+(1-q)[..., None]*B)[self.old]
                err = (manual-out_last[self.old].float()).norm(dim=-1)
                norm = lambda y: self.split(y.norm(dim=-1))[self.old]
                self.geometry = dict(
                    old=self.split(p)[self.old], new=self.split(q)[self.old],
                    log_odds=self.split(swap-right)[self.old],
                    direct=norm(primary), others=norm(other), left=norm(part_left),
                    combined=norm(primary+other), error=err,
                    new_error=(new-out_last[self.changed].float()).norm(dim=-1),
                    scale=manual.norm(dim=-1), new_scale=new.norm(dim=-1))
            update = torch.zeros_like(out_last, dtype=torch.float32)
            for term, mat in (("both", primary+other), ("right", primary), ("others", other),
                              ("left", part_left), ("other", other-part_left)):
                update += self.parts[term]*self.split(mat)
            corrected = (out_last.float()+update).to(out_last.dtype)
            assert torch.equal(out_last[self.old], corrected[self.same])
            out_last.copy_(corrected)
            return (x,)
        add(att, rope, pre=True, with_kwargs=True)
        add(att.q_proj, query)
        add(att.o_proj, adjust, pre=True)

    def batch(self, items):
        keep = len(items)
        items = items+[items[-1]]*(self.bs-keep)
        prompts = [(r[0], r["ahd".index(name[0])+1]) for name in self.names for r in items]
        b = Batch(self.s, prompts)
        assert b.r == len(self.s.template)+4
        ids, scores = [], []
        x = b.suffix
        for t in range(5):
            b.i = t
            logits = b.step(x, self.configure)
            y = logits.argmax(-1)
            digit = self.split(logits[:, self.s.digits+[198]].float())
            picked = self.split(y)
            for v in (digit, picked):
                assert torch.equal(v[self.old], v[self.same])
                if t == 0:
                    assert torch.equal(v[self.old], v[self.later])
                    assert torch.equal(v[self.changed], v[self.first])
            ids.append(picked[:, :keep].clone())
            scores.append(digit[:, :keep].clone())
            x = y[:, None]
        return dict(ids=torch.stack(ids, 2).tolist(), scores=torch.stack(scores, 2).tolist(),
                    geometry={k: v[:, :keep].tolist() for k, v in self.geometry.items()})


@torch.inference_mode()
def main(panel, bs, trial=False):
    assert panel in PANELS
    torch.set_float32_matmul_precision("highest")
    s = Model()
    items = rows(panel)
    job = Split(s, bs)
    if trial:
        items = items[:bs]+items[-max(1, bs-1):]
    meta = dict(meta=metadata(), prefix=s.prefix, panel=panel, items=items, names=arms(), bs=bs)
    tag = "key_"+panel
    sig = hashlib.sha256()
    for name in ("key", "key_plan", "identity_plan", "across_plan"):
        sig.update((ROOT/(name+".py")).read_bytes())
    sig.update((ROOT.parent/"circuit"/"engine.py").read_bytes())
    stage = Resume(tag+("_pilot" if trial else ""), dict(meta, sha=sig.hexdigest()), [])
    outputs = []
    for j in range(0, len(items), bs):
        outputs.append(stage(j, lambda: job.batch(items[j:j+bs])))
        if j % (bs*5) == 0:
            print(tag, j, len(items), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if trial:
        print("pilot passed", flush=True)
        return
    name = DATA/(tag+".json.gz")
    temp = name.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(dict(meta, batches=outputs), allow_nan=False,
                                            separators=(",", ":")).encode(), compresslevel=5, mtime=0))
    temp.replace(name)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--pilot" in sys.argv)
