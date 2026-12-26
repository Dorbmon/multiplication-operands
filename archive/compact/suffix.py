"""Replay the reduced prediction in the real remaining blocks."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from suffix_plan import INPUTS, TRACK, settings, stages
from plan_compact import BACKGROUNDS, DATA, PROMPTS, ROOT, SITES, name, read, select
from program import load
from capture import (ALL, Merges, Model, contractions, hooks, inputs, lookups,
                     norm_parameters, set_prefix)
sys.path.insert(0, str(ROOT))
from report import interventions
from batches import Resume


def save(tag, result):
    p = DATA/(tag+".json.gz")
    q = p.with_suffix(".part")
    q.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    q.replace(p)


def mixer(layer):
    return layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn


class Upper:
    def __init__(self, s, bs, label, bg, lookup, masks):
        t = self.t = Merges(s, BACKGROUNDS[bg], bs, lookup)
        self.s = s
        self.bs = bs
        self.indices = list(range(t.merge+1, len(s.layers)))
        self.stages = stages(s.key)
        assert self.indices[-1] == 23
        self.attn = {}
        with hooks() as add:
            def cache(i, out):
                z = out[0] if isinstance(out, tuple) else out
                self.attn.setdefault(i, z[0, -1].clone())
            for i in self.indices:
                add(mixer(s.layers[i]), lambda m, a, y, i=i: cache(i, y))
            self.bank = t.trace(t.tables()["mean"])
        self.ref = self.bank[t.merge]["post"][0]
        self.final = self.bank[t.merge]["last"][0]
        self.anchor = t.backgrounds[t.merge]
        gain, _ = norm_parameters(s, s.m.model.norm)
        d = s.m.lm_head.weight[s.digits].double()*gain
        A, arrays = contractions(t, self.bank, masks["128"], inputs(t), d-d.mean(0))
        circuit = load(DATA/(label+".npz"))
        for k, v in arrays.items():
            assert np.array_equal(v, circuit.a[k]), k
        self.vectors = {}
        for k, options in interventions(circuit, masks):
            if k in INPUTS:
                _, z = circuit.run(*np.asarray(ALL).T, **options)
                self.vectors[k] = (torch.as_tensor(z, device="cuda")@A.T).float()
        a = self.vectors["left"]+self.vectors["right"]
        b = self.vectors["full"]
        scale = b.norm(dim=1, keepdim=True)/a.norm(dim=1, keepdim=True).clamp_min(1.e-9)
        self.vectors.update(sum=a, mixed=b-a, size=a*scale)
        assert set(self.vectors) == set(INPUTS)

    def score(self, changes):
        """Send a change to the end of the model, with all further updates fixed."""
        ids, logits = [], []
        for n, row in self.t.fill(changes):
            h, z = self.t.score((self.final.float()+row).bfloat16())
            ids += h[:n].tolist()
            logits += z[:n].tolist()
        return dict(ids=ids, logits=logits)

    def propagate(self, plan, track):
        """Freeze outputs, never the residual that carries earlier changes."""
        active = plan["input"]
        delta = self.vectors[active]
        bank = self.bank
        final = []
        path = {}
        if track:
            samples = {item: [] for item in self.stages[1:]}

        def hold(value, ref):
            y = value.clone()
            y[:, -1] = ref
            return y

        def freeze(i, out):
            if isinstance(out, tuple):
                return (hold(out[0], self.attn[i]), *out[1:])
            return hold(out, self.attn[i])

        def checkpoint(i, x):
            samples["A"+str(i)].append(x[:n, -1].float()-bank[i]["x"][0].float())

        with hooks() as add:
            for i in self.indices:
                layer = self.s.layers[i]
                if i in plan["attention"]:
                    add(mixer(layer), lambda m, a, y, i=i: freeze(i, y))
                if i in plan["mlp"]:
                    add(layer.mlp, lambda m, a, y, i=i: hold(y, bank[i]["y"][0]))
                if track:
                    add(layer.post_attention_layernorm, lambda m, a, i=i: checkpoint(i, a[0]), pre=True)
            for n, v in self.t.fill(delta):
                t = self.anchor.expand(self.bs, -1, -1).clone()
                t[:, -1] = (self.ref.float()+v).bfloat16()
                for i in self.indices:
                    t = self.s.layers[i](t, **self.t.kw[i])
                    if track:
                        samples["M"+str(i)].append(t[:n, -1].float()-bank[i]["post"][0].float())
                final.append(t[:n, -1].float()-self.final.float())
        end = torch.cat(final)
        if track:
            path["start"] = delta
            for stage, values in samples.items():
                path[stage] = torch.cat(values)
            assert torch.equal(path[self.stages[-1]], end)
        return end, path

    def curves(self, plans, previous):
        paths, output = {}, {}
        for label in TRACK:
            _, path = self.propagate(plans[label], True)
            paths[label] = path
        paths["late_add"] = {j: paths["left"][j]+paths["right"][j] for j in self.stages}
        assert torch.equal(paths["late_add"]["start"], paths["sum"]["start"])
        for label, path in paths.items():
            output[label] = {j: self.score(v) for j, v in path.items()}
        for field in ("ids", "logits"):
            assert output["full"]["start"][field] == previous["direct" if field == "ids" else "direct_logits"]
            assert output["full"][self.stages[-1]][field] == previous[field]
        return output


@torch.inference_mode()
def main(key, bs, tags):
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    plans = settings(key)
    masks = select(key)
    signature = hashlib.sha256()
    for item in ("compact/suffix", "compact/suffix_plan", "compact/report", "compact/plan_compact",
                 "compact/program", "compact/capture", "isolated/run", "isolated/merge", "isolated/design"):
        signature.update((ROOT.parent/(item+".py")).read_bytes())
    for fmt in tags or list(PROMPTS):
        pilot = fmt == "pilot"
        p = "original" if pilot else fmt
        set_prefix(s, PROMPTS[p])
        lookup = lookups(s, 90)
        for bg in BACKGROUNDS:
            label = name(key, p, bg)
            tag = "suffix_"+label
            if (DATA/(tag+".json.gz")).is_file() and not pilot:
                continue
            orig = read(label)
            assert orig["bs"] == bs and orig["meta"] == s.meta()
            engine = Upper(s, bs, label, bg, lookup, masks)
            out = dict(meta=s.meta(), cases=ALL, reference=BACKGROUNDS[bg], bs=bs, plans=plans,
                       stages=engine.stages)
            prior = orig["replay"]["reduced"]
            stage = Resume(tag, dict(out, code=signature.hexdigest(),
                           program=hashlib.sha256((DATA/(label+".npz")).read_bytes()).hexdigest()),
                           ["scoring", "repeat", "fixed_input", "fixed_plan"])
            out["curves"] = stage("curves", lambda: engine.curves(plans, prior))
            print(label, "curves", time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
            out["trials"] = {}
            for arm, plan in plans.items():
                if arm in TRACK:
                    values = out["curves"][arm][engine.stages[-1]]
                else:
                    if pilot and arm not in ("full_attention"+str(engine.indices[0]),
                                             "full_mlp"+str(engine.indices[-1]), "full_only_mlp"):
                        continue
                    values = stage(arm, lambda: engine.score(engine.propagate(plan, False)[0]))
                    print(label, arm, time.ctime(), torch.cuda.max_memory_allocated()/2**30, flush=True)
                out["trials"][arm] = values
            if pilot:
                print("pilot passed", flush=True)
                return
            save(tag, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
