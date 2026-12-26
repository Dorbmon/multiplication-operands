"""Exact integer scan and clean restoration on the 160 expansion recipients."""

import itertools, time, re
import torch
from study import Study, save


def bases(states, train):
    # Fit held-out contrasts at each suffix position separately.
    x = torch.stack([states[f] for f in train]).cpu().double()
    a, b = torch.tensor(train).T

    def indicator(z):
        return torch.nn.functional.one_hot(z).double()

    def residual(y, z):
        return y - z @ (torch.linalg.pinv(z) @ y)

    result = {}
    for name, target, nuisance in [
        ("factor", indicator(b), indicator(a)),
        ("product", indicator(a * b), torch.cat([indicator(a), indicator(b)], 1)),
    ]:
        design = residual(target, nuisance)
        # Left singular vectors of the contrast matrix span hidden directions.
        contrast = x.permute(1, 2, 0) @ design
        u, s, _ = torch.linalg.svd(contrast, full_matrices=False)
        assert (s[:, 3] > 1e-6).all()
        result[name] = u[:, :, :4].float().cuda()
    return result


class Replay:
    def __init__(self, s, local, jobs=None):
        self.s = s
        self.jobs = s.jobs(local) if jobs is None else jobs
        x = torch.tensor([s.ids[f] for f, _, _ in self.jobs]).cuda()
        self.x = x[:, -2:]
        self.past = s.m(x[:, :-2], use_cache=True, logits_to_keep=1).past_key_values
        self.length = x.size(1) - 2
        self.native = {}
        self.modules = {}
        # Attention head outputs are concatenated before o_proj.
        if not local:
            for i in range(12, len(s.layers)):
                self.modules["attn" + str(i)] = s.layers[i].self_attn.o_proj
                self.modules["mlp" + str(i)] = s.layers[i].mlp
        self.clean = self.run(record=True)

    def run(self, i=None, delta=None, restore=None, head=None, record=False):
        handles = []

        def patch(mod, args, h):
            return (h.float() + delta).to(h.dtype)

        if i is not None:
            handles.append(self.s.layers[i].register_forward_hook(patch))

        def transform(key, h):
            if record:
                self.native[key] = h.clone()
                return h
            if head is None or key.startswith("mlp"):
                return self.native[key]
            out = h.clone()
            sl = (
                slice(head * 64, (head + 1) * 64)
                if isinstance(head, int)
                else slice(head[0] * 64, (head[1] + 1) * 64)
            )
            out[:, :, sl] = self.native[key][:, :, sl]
            return out

        for k, module in self.modules.items():
            if not record and k not in (
                [restore] if isinstance(restore, str) else restore or []
            ):
                continue
            if k.startswith("attn"):
                handles.append(
                    module.register_forward_pre_hook(
                        lambda m, a, key=k: (transform(key, a[0]),)
                    )
                )
            else:
                handles.append(
                    module.register_forward_hook(
                        lambda m, a, h, key=k: transform(key, h)
                    )
                )
        self.past.crop(self.length)

        def step(x):
            return (
                self.s.m(x, past_key_values=self.past, use_cache=True, logits_to_keep=1)
                .logits[:, -1]
                .argmax(-1, keepdim=True)
            )

        try:
            tokens = [step(self.x)]
        finally:
            for h in handles:
                h.remove()
        for _ in range(4):
            tokens.append(step(tokens[-1]))
        answers = []
        for ids in torch.cat(tokens, 1).tolist():
            text = self.s.t.decode(ids, skip_special_tokens=True)
            match = re.match(r"^(\d+)(?=\n)", text)
            answers.append(
                dict(ids=ids, text=text, value=int(match[1]) if match else None)
            )
        return answers


def project(delta, q):
    return torch.einsum("btd,tdr,ter->bte", delta, q, q)


if __name__ == "__main__":
    s = Study(0, "mul")
    assert s.m.config.num_attention_heads == 14 and s.m.config.hidden_size == 896
    donors = {d for _, d, _ in s.jobs()}
    train = [
        [
            f
            for f in itertools.product(range(1, 10), repeat=2)
            if f not in donors and sum(f) % 3 != k
        ]
        for k in range(3)
    ]
    cache = s.capture(range(24), list(itertools.product(range(1, 10), repeat=2)))
    runs = [Replay(s, False), Replay(s, True)]
    data = dict(
        train=train,
        clean=[r.clean for r in runs],
        scan={},
        spaces={},
        restore={},
        heads={},
    )

    def store(key):
        save("gpu_trace.json", data)
        print(time.ctime(), key, flush=True)

    def differences(i):
        return torch.stack([cache[i][d] - cache[i][l] for _, d, l in s.jobs()])

    for i in range(24):
        delta = differences(i)
        data["scan"][i] = [r.run(i, delta) for r in runs]
        store(i)
    for i in (11, 15, 16):
        delta = differences(i)
        fitted = [bases(cache[i], facts) for facts in train]
        for label in ["factor", "product"]:
            z = torch.empty_like(delta)
            for fold, basis in enumerate(fitted):
                ix = [
                    j
                    for j, (_, _, local) in enumerate(s.jobs())
                    if sum(local) % 3 == fold
                ]
                q = basis[label]
                z[ix] = project(delta[ix], q)
            for seed in [None, 17, 29, 53]:
                if seed is None:
                    change = z
                else:
                    gen = torch.Generator().manual_seed(seed)
                    random_q = torch.linalg.qr(
                        torch.randn(q.shape, generator=gen)
                    ).Q.cuda()
                    change = project(delta, random_q)
                    change *= z.norm(dim=-1, keepdim=True) / change.norm(
                        dim=-1, keepdim=True
                    ).clamp_min(1e-10)
                    assert torch.allclose(
                        change.norm(dim=-1), z.norm(dim=-1), rtol=1e-4
                    )
                key = f"{i}_{label}_{seed}"
                data["spaces"][key] = [r.run(i, change) for r in runs]
                store(key)
    r = runs[0]
    delta = differences(11)
    for key in r.modules:
        data["restore"][key] = r.run(11, delta, key)
        store(key)
    # Select the attention block with fewest single-donor hits on first 40 cases.
    import json

    obs = json.load(open("0_mul.json"))
    clean = {tuple(f): o["value"] for f, o in zip(obs["facts"], obs["clean"])}
    valid = [
        all(
            clean[tuple(f)] == f[0] * f[1]
            for f in [c["base"], c["local"], *c["donors"]]
        )
        for c in s.cases
    ]

    def dev(key):
        return sum(
            row["value"] == f[0] * d[1]
            for j, (row, (f, d, l)) in enumerate(zip(data["restore"][key][:80], r.jobs))
            if valid[j // 2]
        )

    key = min((k for k in r.modules if k.startswith("attn")), key=dev)
    data["selected"] = key
    for head in range(14):
        data["heads"][head] = r.run(11, delta, key, head)
        store((key, head))
