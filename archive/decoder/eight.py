"""Generate whole answers for the 256 subsets and fixed-size alternatives."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from cutset import Full, Bank, PROMPTS, default_weights
from eight_design import panels, which
from replay_cutset import digest, record
from settings import test, development, write, snapshot
from upper_cpu import DIGEST, REV


def norm(x, gain):
    return x * torch.rsqrt((x*x).mean(-1, keepdim=True) + 1.e-6) * gain


def rotary(x, cs):
    lo, hi = x.chunk(2, -1)
    return x * cs[0] + torch.cat((-hi, lo), -1) * cs[1]


def attend(q, memory):
    """One query per head with either two groups or 14 individual heads."""
    k, v = memory.unbind(0)
    q = q.reshape(len(q), k.shape[1], -1, 64)
    scores = (q @ k.transpose(-1, -2)) * 0.125
    return (torch.softmax(scores, -1) @ v).reshape(len(q), 896)


class Generate:
    def __init__(self, model, device):
        self.device = device
        self.embed = self.tensor(model.embed)
        self.gain = self.tensor(model.gain)
        self.layers = [{k: self.tensor(v) for k, v in w.items()} for w in model.layers]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def set_inputs(self, bank, source):
        m = bank.m
        self.off = bank.start
        self.n = source.shape[2]
        self.source = self.tensor(source)
        self.constant = self.tensor(bank.constant[:, :, None])
        self.cs = [[self.tensor(a) for a in pair] for pair in m.cs]
        self.mem = torch.empty((24, 2, self.n, 2, self.off+8, 64), device=self.device)
        self.mem[..., :self.off, :] = self.tensor(m.fixed[..., :self.off, :])

    def __call__(self, use):
        # When a head is restricted, the effective keys and values selected
        # here are the only paths from the question into the computation.
        off = self.off
        mem = self.mem
        mem[..., off:off+4, :] = self.constant
        mixed = {}
        for z, enabled in enumerate(use):
            if enabled.all():
                mem[z, ..., off:off+4, :] = self.source[z]
            elif enabled.any():
                mixed[z] = self.tensor(enabled[..., None])
        ids = torch.full((self.n,), 28, device=self.device, dtype=torch.long)
        emitted = []
        gaps = []
        for pos in range(off+4, off+8):
            x = self.embed[ids]
            for z, w in enumerate(self.layers):
                y = norm(x, w['input_layernorm.weight'])

                def project(kind):
                    key = 'self_attn.'+kind+'_proj.'
                    return (y @ w[key+'weight'].T + w[key+'bias']).reshape(self.n, -1, 64)

                query = rotary(project('q'), self.cs[pos])
                mem[z, 0, :, :, pos] = rotary(project('k'), self.cs[pos])
                mem[z, 1, :, :, pos] = project('v')
                prefix = mem[z, ..., :pos+1, :]
                if z in mixed:
                    prefix = prefix.repeat_interleave(7, dim=2)
                    slot = prefix[..., off:off+4, :]
                    slot.copy_(torch.where(mixed[z], self.source[z].repeat_interleave(7, dim=2), slot))
                read = attend(query, prefix)
                x = x + read @ w['self_attn.o_proj.weight'].T
                y = norm(x, w['post_attention_layernorm.weight'])
                gate = torch.nn.functional.silu(y @ w['mlp.gate_proj.weight'].T)
                x = x + (gate * (y @ w['mlp.up_proj.weight'].T)) @ w['mlp.down_proj.weight'].T
            peaks, winners = (norm(x, self.gain) @ self.embed.T).topk(2, dim=-1)
            ids = winners[:, 0]
            emitted.append(ids)
            gaps.append(peaks[:, 0] - peaks[:, 1])
        return record(torch.stack(emitted, 1).cpu().numpy(), torch.stack(gaps, 1).cpu().numpy())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', choices=['dev', *PROMPTS])
    p.add_argument('--weights', type=Path, default=default_weights())
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    plans, names = panels()
    m = Full(args.weights)
    model = Generate(m, args.device)
    for tag in args.runs:
        rows = development() if tag == 'dev' else test()
        prefix = PROMPTS['original' if tag == 'dev' else tag]
        m.set_prefix(prefix)
        bank = Bank(m)
        if args.pilot and args.device == 'cpu':
            rows = rows[::80]
        source = bank.supply(rows)
        reference = snapshot('cutset_dev')
        if tag != 'new':
            for key, value in [('right', bank.right), ('mean', bank.constant)]:
                assert digest(value) == reference['meta'][key]
        model.set_inputs(bank, source)
        print('start', tag, len(rows), time.ctime(), flush=True)
        meta = dict(tag=tag, sha256=DIGEST, revision=REV, torch=str(torch.__version__),
                    numpy=np.__version__, device=args.device, prefix=prefix, source=digest(source),
                    right=digest(bank.right), mean=digest(bank.constant))
        out = dict(meta=meta, names=names, rows=rows, results={},
                   alternatives={k: which(use) for k, use in plans.items() if '_' in k and use.sum() < 10})
        cache = {}
        for i, (name, use) in enumerate(plans.items()):
            if args.pilot and name not in ('0', '255', 'block16_4', 'outside_8', 'all', 'all_no78'):
                continue
            key = use.tobytes()
            if key not in cache:
                cache[key] = model(use)
            obs = out['results'][name] = cache[key]
            if args.pilot and args.device == 'cpu':
                ids, gap = bank.decode(source, use)
                assert np.array_equal(obs['ids'], ids)
                assert np.max(np.abs(gap - obs['gap'])) < 0.003
            if i % 16 == 0 or args.pilot or i == len(plans)-1:
                print(tag, i, name, len(cache), time.ctime(), torch.cuda.max_memory_reserved()/2**30,
                      flush=True)
        if not args.pilot:
            write('eight_'+tag, out)


if __name__ == '__main__':
    main()
