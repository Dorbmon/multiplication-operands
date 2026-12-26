"""CUDA extension. Run from this directory. Outputs contain every generated token."""

import json, random, itertools, sys, time, re
from pathlib import Path
import torch, transformers
from models import load

MODELS = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-1.7B", "allenai/OLMo-2-0425-1B"]
PAIRS = [
    [(2, 6), (3, 4)],
    [(2, 8), (4, 4)],
    [(2, 9), (3, 6)],
    [(3, 8), (4, 6)],
    [(4, 9), (6, 6)],
]
PREFIX = {"*": "23*4=92\n67*5=335\n", "+": "23+4=27\n67+5=72\n"}


def panel(task, extra=0):
    rng = random.Random(716)
    old = {
        tuple(c["base"])
        for c in json.loads(Path("../data/protocol.json").read_text())["panel"]
    }
    scale = 100 if task == "long" else 10
    used = old | {(23, 4), (67, 5)}
    cases = []
    for i in range(160 + extra if task == "mul" else 80):
        pair = (
            PAIRS[i % 5]
            if task != "add"
            else [
                [(2, 9), (3, 8)],
                [(3, 9), (4, 8)],
                [(4, 9), (5, 8)],
                [(5, 9), (6, 8)],
                [(6, 9), (7, 8)],
            ][i % 5]
        )
        donors = [x[::-1] if rng.randrange(2) else x for x in pair]
        opts = list(itertools.product(range(2, 10), range(1, scale), range(2, 10)))
        rng.shuffle(opts)
        for a, u, b in opts:
            n = scale * a + u if task != "add" else 10 * u + a
            if (n, b) in used or any(c == a or d == b for c, d in donors):
                continue
            if task == "add":
                p = sum(donors[0])
                if (
                    a + b < 10
                    or a + b == p
                    or any(
                        len({n + b, n + d, n - a + p, n - a + c + b}) < 4
                        for c, d in donors
                    )
                ):
                    continue
                partial = n - a + p
            else:
                p = donors[0][0] * donors[0][1]
                partial = scale * p + u * b
                if u * b < scale or a * b < 10 or a * b // 10 == p // 10:
                    continue
                if any(
                    len(
                        {
                            partial,
                            (scale * c + u) * b,
                            n * d,
                            (scale * c + u) * d,
                            n * b,
                            p,
                            n * b // 100 * 100 + p,
                        }
                    )
                    != 7
                    or min((scale * c + u) * b, n * d, (scale * c + u) * d) < 10 * scale
                    for c, d in donors
                ):
                    continue
            used.add((n, b))
            cases.append(
                dict(base=[n, b], local=[a, b], donors=donors, partial=partial)
            )
            break
        else:
            raise ValueError(i)
    return cases


def calc(f, op):
    a, b = f
    return a * b if op == "*" else a + b


class Study:
    def __init__(self, k, task, extra=0):
        self.t, self.m = load(MODELS[k])
        self.layers = self.m.model.layers
        self.op = "+" if task == "add" else "*"
        self.cases = panel(task, extra)[160 if extra else 0 :]
        self.facts = sorted(
            {
                tuple(f)
                for c in self.cases
                for f in [c["base"], c["local"], *c["donors"]]
            }
        )
        self.meta = dict(
            device=torch.cuda.get_device_name(),
            model=MODELS[k],
            revision=Path(self.m.config._name_or_path).name,
            task=task,
            torch=torch.__version__,
            transformers=transformers.__version__,
            depth=len(self.layers),
            prefix=PREFIX[self.op],
            cases=self.cases,
        )
        self.ids = {}
        for a, b in self.facts:
            ids = self.encode(a, b)
            assert (
                ids[-2:] == self.t.encode(f"{b}=", add_special_tokens=False)
                and len(ids[-2:]) == 2
            )
            self.ids[a, b] = ids

    def encode(self, a, b):
        return self.t.encode(
            PREFIX[self.op] + f"{a}{self.op}{b}=", add_special_tokens=False
        )

    def capture(self, indices, facts):
        out = {i: {} for i in indices}
        x = torch.tensor([self.encode(*f) for f in facts]).cuda()

        def save(i):
            def hook(module, args, h):
                out[i].update(zip(facts, h[:, -2:].float().clone()))

            return hook

        handles = [self.layers[i].register_forward_hook(save(i)) for i in indices]
        try:
            self.m(x, use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        return out

    def generate(self, jobs, layer=None, cache=None, project=None):
        # jobs = (recipient, donor, local), grouped by token length to avoid padding
        ans = [None] * len(jobs)
        for width in sorted({len(self.ids[f]) for f, _, _ in jobs}):
            idx = [i for i, (f, _, _) in enumerate(jobs) if len(self.ids[f]) == width]
            for offset in range(0, len(idx), 64):
                ix = idx[offset : offset + 64]
                x = torch.tensor([self.ids[jobs[i][0]] for i in ix]).cuda()
                if layer is not None:
                    delta = torch.stack(
                        [cache[jobs[i][1]] - cache[jobs[i][2]] for i in ix]
                    )
                    if project is not None:
                        delta = project(delta)

                    def patch(module, args, h):
                        handle.remove()
                        h = h.clone()
                        h[:, -2:] = (h[:, -2:].float() + delta).to(h.dtype)
                        return h

                    handle = self.layers[layer].register_forward_hook(patch)
                try:
                    y = self.m.generate(
                        x,
                        attention_mask=torch.ones_like(x),
                        max_new_tokens=5,
                        pad_token_id=self.t.eos_token_id,
                        do_sample=False,
                    )[:, width:]
                finally:
                    if layer is not None:
                        handle.remove()
                for i, row in zip(ix, y.tolist()):
                    text = self.t.decode(row, skip_special_tokens=True)
                    match = re.match(r"^(\d+)(?=\n)", text)
                    ans[i] = dict(
                        ids=row, text=text, value=int(match[1]) if match else None
                    )
        return ans

    def jobs(self, isolated=False, sham=False):
        return [
            (tuple(c["local" if isolated else "base"]), tuple(d), tuple(c["local"]))
            for c in self.cases
            for d in ([c["local"]] if sham else c["donors"])
        ]


def save(path, data):
    tmp = Path(path + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


if __name__ == "__main__":
    k = int(sys.argv[1])
    task = sys.argv[2]
    s = Study(k, task)
    path = f"{k}_{task}.json"
    data = s.meta
    data["facts"] = s.facts
    data["clean"] = s.generate([(f, None, None) for f in s.facts])

    def log(key):
        save(path, data)
        print(time.ctime(), path, key, len(data[key]), flush=True)

    log("clean")
    mid = len(s.layers) // 2 - 1
    late = 2 * len(s.layers) // 3 - 1
    cache = s.capture([mid, late], [f for f in s.facts if f[0] < 10])
    data["matched"] = s.generate(s.jobs())
    data["sham"] = s.generate([(f, l, l) for f, d, l in s.jobs()], mid, cache[mid])
    log("sham")
    for name, i in [("mid", mid), ("late", late)]:
        for arm in ["base", "local"]:
            key = name + "_" + arm
            jobs = s.jobs(arm == "local")
            unique = list(dict.fromkeys(jobs))
            results = dict(zip(unique, s.generate(unique, i, cache[i])))
            data[key] = [results[j] for j in jobs]
            log(key)
