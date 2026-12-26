"""Exhaust the ways X and V can reach the first generated position in the final seven blocks."""
import base64
from contextlib import nullcontext
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from second_plan import BITS, REF, DATA, ROOT, PROMPTS, data
from continuation import Decoder, Model, Resume, means


class Paths(Decoder):
    def screen(self, indices, first, targets, expect_token, expect_z):
        s = self.s
        n = len(indices)
        assert n <= self.bs

        def pad(a):
            if len(a) == self.bs:
                return a
            return np.concatenate((a, np.repeat(a[:1], self.bs-len(a))))

        q = torch.as_tensor(pad(targets), device="cuda")
        old = torch.zeros_like(q)
        a = s.batch([self.facts[j] for j in pad(indices)])
        tokens = torch.cat([a, torch.tensor(pad(first), device="cuda")[:, None]], 1)
        assert tokens.shape == (self.bs, s.e+2)
        kw, check = self.step_kwargs(tokens.repeat(4, 1), torch.cat([old, q, old, q]),
                                     torch.cat([old, old, q, q]))
        opts = [dict(kw[j], ple_input_ids=tokens) for j in range(40)]
        x = s.m.model.embed_tokens(tokens).repeat(1, 1, s.c.hc_count)
        for j in range(32):
            x = s.layers[j](x, **opts[j])
        # Block 32 changes only E. X is computed fresh on this sequence.
        ref = []
        for a in (old, q):
            state = {"x": [], "v": []}
            with self.modify(a, old, state):
                fn = s.layers[32] if not ref else s.layers[32].forward
                ref.append(fn(x.clone(), **opts[32]))
            assert len(state["x"]) == 1
        assert torch.equal(ref[0][:, :s.e], ref[1][:, :s.e])
        assert torch.equal(ref[0][:, -1], ref[1][:, -1])
        branches = [ref[0][:, -1].clone()]
        vals = []
        # Each list entry holds precisely the single state at T. Rebuild
        # every prompt from its actual through-E input before calling a block.
        for i in range(33, 40):
            choices = 2 if i < 38 else 4
            before, after = len(branches), []
            outcomes = []
            checks = []
            for j in range(choices):
                x = ref[j % len(ref)]
                anchor = None
                state = {"x": [], "v": []}
                with self.modify(old, q, state) if i == 38 and j >= 2 else nullcontext():
                    for k, previous in enumerate(branches):
                        # Stage weights once. The first call runs the streaming
                        # pre-hook and subsequent calls reuse the identical weights.
                        args = x.clone()
                        args[:, -1] = previous
                        fn = s.layers[i] if j == k == 0 else s.layers[i].forward
                        h = fn(args, **opts[i])
                        if anchor is None:
                            anchor = h
                            if j:
                                assert torch.equal(anchor[:, :s.e], outcomes[0][:, :s.e])
                            outcomes.append(anchor)
                        else:
                            # The chosen state at E cannot depend on a future
                            # query. Also require invariance of every earlier token.
                            checks.append((h[:, :s.e+1] == anchor[:, :s.e+1]).all())
                        if i < 39:
                            after.append(h[:, -1].clone())
                        else:
                            vals.append(self.score(s.m.model.hyper_connection_mixer(h)))
                    assert len(state["v"]) == (before if i == 38 and j >= 2 else 0)
            if checks:
                assert torch.stack(checks).all()
            ref = outcomes
            branches = after
            assert (len(after) if i < 39 else len(vals)) == choices*before
        assert len(vals) == 512
        ids, scores = [torch.stack(t) for t in zip(*vals)]
        if check is not None:
            take, (y, z), _ = check
            assert torch.equal(ids[REF].flatten()[take], y)
            assert torch.equal(scores[REF].flatten(0, 1)[take], z)
        assert np.array_equal(ids[REF, :n].cpu().numpy(), expect_token)
        assert np.array_equal(scores[REF, :n].cpu().numpy(), expect_z)

        def encode(x, dtype):
            arr = x[:, :n].contiguous().cpu().numpy().astype(dtype)
            return base64.b64encode(arr.tobytes()).decode("ascii")
        assert torch.equal(scores, scores.bfloat16().float())
        return dict(ids=encode(ids, "<i4"), logits=encode(scores.bfloat16().view(torch.uint16), "<u2"), n=n)


@torch.inference_mode()
def main(bs, mode):
    torch.set_float32_matmul_precision("highest")
    pilot = mode == "pilot"
    tag = "original" if pilot else mode
    assert tag in PROMPTS and bs == 80
    meta, inds, first, goals, never, ids, scores = data(tag)
    model = Model("q4")
    net = Paths(model, bs, PROMPTS[tag], 1)
    net.prepare(tag)
    assert model.meta() == meta
    sel = np.arange(len(goals))
    if pilot:
        sel = np.random.default_rng(594).choice(len(goals), bs, replace=False)
    header = dict(meta=meta, index=inds[sel].tolist(), first=first[sel].tolist(), levels=goals[sel].tolist(),
                  bs=bs, tag=tag, bits=BITS, reference=REF)
    sig = hashlib.sha256()
    for k in ("second", "second_plan", "continuation", "tail_plan", "mixed_plan", "joint_plan",
              "plan", "tower", "run", "recurrent"):
        sig.update((ROOT/(k+".py")).read_bytes())
    for v in [*means(), ids, scores]:
        sig.update(v.tobytes())
    key = "second_"+mode
    stage = Resume(key, dict(header, signature=sig.hexdigest()), ["consensus", "repeat", "matched"])
    batches = []
    for j in range(0, len(sel), bs):
        part = sel[j:j+bs]
        batch = stage(j, lambda: net.screen(inds[part], first[part], goals[part], ids[:, part], scores[:, part]))
        batches.append(batch)
        print(key, j, len(sel), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if pilot:
        print("pilot passed")
        return
    file = DATA/(key+".json.gz")
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(dict(header, groups=batches),
                                      separators=(",", ":"), allow_nan=False).encode(), compresslevel=4, mtime=0))
    tmp.replace(file)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
