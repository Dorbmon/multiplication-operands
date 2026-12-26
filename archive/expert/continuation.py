"""Qwen4 completions after assigning a joint first digit at two sites."""
import hashlib
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch

from joint_plan import means
from mixed_plan import BRANCHES
from tail_plan import trials, ARMS
from plan import EXPERT, ROOT, PROMPTS, table, grid, unpack
from transformers.integrations import moe
from consensus import capture_terms
from repeat import set_prefix
from recurrent import Model, Resume, archive, convolution, hooks
from tower import Tower, single


def pad(a, bs):
    k = (-len(a)) % bs
    if k == 0:
        return a
    return torch.cat([a, a[0:1].expand(k, *a.shape[1:])])


class Decoder(Tower):
    def __init__(self, s, bs, prefix, window):
        self.s, self.bs, self.window = s, bs, window
        self.facts = grid()
        set_prefix(s, prefix)

    def prepare(self, tag):
        old = table(tag)
        assert self.s.meta() == old["meta"]
        self.joint = table("joint_"+tag)
        self.table_ids = torch.as_tensor(self.joint["results"]["ids"], device="cuda")
        self.table_logits = torch.tensor(self.joint["results"]["scores"], device="cuda")
        self.rows = torch.as_tensor(self.joint["index"], device="cuda")
        self.ref_v = torch.tensor(unpack(table("disentangle_"+tag)["values"], 4096),
                                  dtype=torch.bfloat16, device="cuda")
        self.em, self.vm = [torch.tensor(t, dtype=torch.bfloat16, device="cuda") for t in means()]
        self.kw_by_length = {}
        self.flags = {k: torch.tensor(list(BRANCHES.values()), device="cuda")[:, d]
                      for d, k in enumerate(["expert", "lag"])}
        self.ref_x = torch.tensor(unpack(old["obs"]["z"]), dtype=torch.bfloat16, device="cuda")
        self.verified = set()
        assert self.s.e == self.s.r+1

    @contextmanager
    def modify(self, experts, lags, states):
        """Apply both assignments to the current sequence, with its live router."""
        bs = self.bs
        s = self.s
        mlp = s.layers[32].mlp
        record = {}

        def at_e(x):
            return x.reshape(bs, -1, x.size(-1))[:, s.e].contiguous()

        def routing(m, a, h):
            record["index"] = at_e(h[2])
            record["weight"] = at_e(h[1])

        def shared(m, args, h):
            record["shared" if m is mlp.shared_expert else "gate"] = at_e(h)

        def apply(m, a, out):
            x = at_e(a[0])
            idx, weight = record["index"], record["weight"]
            fixed = torch.sigmoid(record["gate"])*record["shared"]
            with capture_terms() as raw:
                original = m.experts(x, idx, weight)
            assert len(raw) == 1 and torch.equal(original+fixed, at_e(out))
            z = m.experts._apply_gate(single(x, m.experts.gate_up_proj[EXPERT]))
            states["x"].append(z)
            choose = (idx == EXPERT) & (experts > 0)[:, None]
            replace = single(self.em[experts-1].contiguous(), m.experts.down_proj[EXPERT])
            terms = torch.where(choose[..., None], replace[:, None], raw[0])
            edit = moe._weighted_sum(terms, weight)+fixed
            untouched = ~choose.any(1)
            assert torch.equal(edit[untouched], at_e(out)[untouched])
            out[:, s.e] = edit
            return out

        def v_edit(base, module, x, args, opts):
            h = base(module, x, *args, **opts)
            if args[1] != 38:
                return h
            original = x[:, 4096:, s.r]
            states["v"].append(original.clone())
            swap = x.clone()
            swap[:, 4096:, s.r] = torch.where((lags > 0)[:, None], self.vm[lags-1], original)
            z = base(module, swap, *args, **opts)
            assert torch.equal(z[:, :4096, s.e], h[:, :4096, s.e])
            assert torch.equal(z[lags == 0, :, s.e], h[lags == 0, :, s.e])
            h[:, 4096:, s.e] = z[:, 4096:, s.e]
            return h
        with hooks() as add, convolution(v_edit):
            add(mlp.gate, routing)
            for m in (mlp.shared_expert, mlp.shared_expert_gate):
                add(m, shared)
            add(mlp, apply)
            yield

    def step_kwargs(self, seq, experts, lags):
        """Read masks and rotations and check all arms at the current length."""
        s = self.s
        length = seq.shape[1]
        active = (experts > 0) | (lags > 0)
        key = length, bool(active.any())
        if key in self.verified:
            return self.kw_by_length[length], None
        self.verified.add(key)
        n = len(seq)//4
        order = torch.arange(self.bs, device="cuda")
        # Include distinct assignments from the same 20 rows in each arm.
        q = order//4
        if key[1]:
            rows = torch.nonzero(active[-n:], as_tuple=True)[0]
            q = rows[q % len(rows)]
        take = (order % 4)*n+q
        tokens = seq[take]
        kwargs = {}

        def save(layer):
            def hook(m, args, kw, output):
                assert kw.get("cache") is None and torch.equal(kw["ple_input_ids"], tokens)
                kwargs[layer] = kw
            return hook

        states = {"x": [], "v": []}
        with self.modify(experts[take], lags[take], states), hooks() as add:
            for i, layer in enumerate(s.layers):
                add(layer, save(i), kw=True)
            h = s.m.model(tokens, use_cache=False).last_hidden_state
        assert len(kwargs) == 40 and all(len(v) == 1 for v in states.values())
        self.kw_by_length[length] = kwargs
        return kwargs, (take, self.score(h), states)

    def step(self, seq, experts, lags, incoming, observation):
        # Group identical input strings only before the first causal edit.
        bs, s = self.bs, self.s
        lim = len(seq)
        kw, check = self.step_kwargs(seq, experts, lags)
        unique, inv = torch.unique(seq, dim=0, return_inverse=True)
        tokens = pad(unique, bs)
        h = s.m.model.embed_tokens(tokens).repeat(1, 1, s.c.hc_count)
        arms, values = pad(experts, bs), pad(lags, bs)
        states = {"x": [], "v": []}
        for j, layer in enumerate(s.layers):
            if j == 32:
                tokens = pad(seq, bs)
                h = h[pad(inv, bs)]
            for i, x in enumerate(h.split(bs)):
                ix = slice(i*bs, (i+1)*bs)
                fn = layer if i == 0 else layer.forward
                opts = dict(kw[j], ple_input_ids=tokens[ix])
                if j in (32, 38):
                    with self.modify(arms[ix], values[ix], states):
                        x.copy_(fn(x, **opts))
                else:
                    x.copy_(fn(x, **opts))
        results = []
        for x in h.split(bs):
            y = s.m.model.hyper_connection_mixer(x)
            results.append((*self.score(y), *self.score(y[:, :s.e+1])))
        ids, scores, first, z = [torch.cat(q)[:lim] for q in zip(*results)]
        observed = {k: torch.cat(v)[:lim] for k, v in states.items()}
        if check is not None:
            take, output, traced = check
            for a, ref in zip((ids, scores), output):
                assert torch.equal(a[take], ref)
            for name, values0 in observed.items():
                assert torch.equal(values0[take], traced[name][0])
        diagnostics = dict(first=first.tolist(), scores=z.tolist())
        for k, reference in (("x", self.ref_x), ("v", self.ref_v)):
            diff = (observed[k].float()-reference[incoming].float())
            diagnostics[k] = dict(changed=(diff != 0).sum(-1).tolist(),
                                  maximum=diff.abs().amax(-1).tolist())
        if seq.shape[1] == s.e+1:
            assert torch.equal(first, ids) and torch.equal(scores, z)
            assert torch.equal(ids, observation[0]) and torch.equal(z, observation[1])
            assert max(diagnostics["x"]["changed"]+diagnostics["v"]["changed"]) == 0
        return ids, scores, diagnostics

    def finish(self, columns, levels):
        c = torch.as_tensor(columns, device="cuda")
        q = torch.as_tensor(levels, device="cuda")
        n = len(c)
        ids = self.rows[c]
        token = self.s.batch([self.facts[k] for k in ids.tolist()])
        seq = token.repeat(len(ARMS), 1)
        index = c.repeat(len(ARMS))
        incoming = ids.repeat(len(ARMS))
        experts = self.flags["expert"].repeat_interleave(n)*q.repeat(len(ARMS))
        lags = self.flags["lag"].repeat_interleave(n)*q.repeat(len(ARMS))
        observation = self.table_ids[experts, lags, index], self.table_logits[experts, lags, index]
        scores, checks = [], []
        for t in range(4):
            out, logits, diagnostic = self.step(seq, experts, lags, incoming, observation)
            checks.append(diagnostic)
            if t == 0:
                out = out[-n:].repeat(len(ARMS))
            else:
                scores.append(logits)
            seq = torch.cat([seq, out[:, None]], dim=1)
            print("step", t, n, "new first", int((torch.tensor(diagnostic["first"]) !=
                  observation[0].cpu()).sum()), time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
        return dict(ids=seq[:, -4:].view(len(ARMS), n, 4).tolist(), checks=checks,
                    scores=torch.stack(scores, dim=1).view(len(ARMS), n, 3, 10).tolist())


@torch.inference_mode()
def main(bs, window, tag):
    torch.set_float32_matmul_precision("highest")
    pilot = tag == "pilot"
    key = "original" if pilot else tag
    rows, columns, levels = trials()
    if pilot:
        r = np.random.default_rng(31303).choice(len(columns), bs, replace=False)
        columns, levels = columns[r], levels[r]
    s = Model("q4")
    net = Decoder(s, bs, PROMPTS[key], window)
    net.prepare(key)
    assert net.rows.tolist() == rows.tolist()
    header = dict(bs=bs, window=window, tag=key, meta=s.meta(), prefix=PROMPTS[key],
                  index=rows.tolist(), columns=columns.tolist(), levels=levels.tolist(), branches=ARMS)
    sig = hashlib.sha256()
    for p in ("continuation", "tail_plan", "mixed_plan", "joint_plan", "plan",
              "tower", "recurrent", "run", "disentangle_plan"):
        sig.update((ROOT/(p+".py")).read_bytes())
    for t in means():
        sig.update(t.tobytes())
    stage = Resume("tail_"+tag, dict(header, version=sig.hexdigest()), ["consensus", "repeat", "matched"])
    data = []
    for j in range(0, len(columns), bs*window):
        ix = slice(j, j+bs*window)
        data.append(stage(str(j), lambda: net.finish(columns[ix], levels[ix])))
        print("completed", j, len(columns), time.ctime(), flush=True)
    if pilot:
        print("pilot passed")
    else:
        archive("tail_"+tag, dict(header, groups=data))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
