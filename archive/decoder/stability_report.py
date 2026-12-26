"""Repeat the small-budget selections with paired left-operand resampling."""
from base64 import b64decode
import json

import numpy as np

from cutset import BUDGET, PROMPTS, ROLES, SITES, solve
from settings import HERE, snapshot, development
from cutset_report import write
from upper_cpu import REV, DIGEST

SEED = 310577
N = 1000
SIZES = (4, 8)


def select(costs):
    """Vectorize the exact recurrence over resampled sets of left operands."""
    draws = len(costs)
    span = max(SIZES) + 1
    saved = np.zeros((SITES, draws, span), dtype='u1')
    prev = np.full((draws, span), np.inf)
    prev[:, 0] = 0
    for site, row in enumerate(costs.transpose(1, 2, 0)):
        step = np.full_like(prev, np.inf)
        for bits, width in enumerate(BUDGET):
            z = prev[:, :span-width] + row[bits, :, None]
            where = z < step[:, width:]
            np.copyto(step[:, width:], z, where=where)
            np.copyto(saved[site, :, width:], np.uint8(bits), where=where)
        prev = step
    result = {}
    for k in SIZES:
        rem = np.full(draws, k)
        chosen = np.zeros((draws, SITES), dtype='u1')
        for i in reversed(range(SITES)):
            pick = saved[i, np.arange(draws), rem]
            rem -= BUDGET[pick]
            chosen[:, i] = pick
        assert not rem.any() and (BUDGET[chosen].sum(1) == k).all()
        value = costs[np.arange(draws)[:, None], np.arange(SITES), chosen].sum(1)
        np.testing.assert_allclose(value, prev[:, k], atol=1e-10, rtol=1e-10)
        result[k] = chosen
    return result


def unpack(x):
    return (x.reshape(-1, 24, 14, 1) >> np.arange(4)) & 1


def sites(x):
    return [[int(z), int(h), ROLES[r]] for z, h, r in np.argwhere(x)]


def main():
    dev = snapshot('cutset_dev')
    raw = snapshot('selection_stability')
    assert raw['rows'] == dev['rows'] == development()
    assert (raw['revision'], raw['sha256']) == (REV, DIGEST)
    counts = np.random.default_rng(SEED).integers(29, size=(N, 29))
    weights = np.stack([np.bincount(x, minlength=29) for x in counts])
    full = np.asarray(dev['cost']).sum(0).reshape(SITES, 16)
    records = dict(seed=SEED, draws=N, layouts={})
    data = {}
    summary = []
    for tag, prefix in PROMPTS.items():
        r = raw['layouts'][tag]
        assert r['prefix'] == prefix
        if tag == 'original':
            assert r['ids'] == dev['all']['ids']
            for k in ('mean', 'right'):
                assert r[k] == dev['meta'][k]
        assert np.shape(r['ids']) == (261, 4)
        assert r['total'] == sum(t.index(198)+1 if 198 in t else 4 for t in r['ids'])
        costs = np.frombuffer(b64decode(r['errors'], validate=True), dtype='<f8').reshape(29, SITES, 16)
        assert np.isfinite(costs).all() and costs.min() == 0 and (costs[:, :, -1] == 0).all()
        if tag == 'original':
            assert np.all(costs.sum(0) <= full + 1.e-10)
        sampled = weights @ costs.reshape(29, -1)
        trials = np.concatenate([full[None], costs.sum(0, keepdims=True), sampled.reshape(N, SITES, 16)])
        chosen = select(trials)
        # Compare the restricted recurrence and tie-breaking to the full
        # search on the observed costs and two individual resampled draws.
        for i in (0, 1, 2, N+1):
            check = solve(trials[i])[2]
            for k in SIZES:
                assert check[f'b{k}'] == chosen[k][i].tolist()
        records['layouts'][tag] = layout = {}
        for k in SIZES:
            assert chosen[k][0].tolist() == dev['choices'][f'b{k}']
            reference, trimmed, *other = unpack(chosen[k])
            other = np.stack(other)
            same = int((other == reference).all((1, 2, 3)).sum())
            inside = int((other[:, 16].sum((1, 2)) == k).sum())
            freq = other.sum(0)
            assert freq.sum() == N*k
            data[tag, k] = freq
            overlap = int((reference & trimmed).sum())
            layout[k] = dict(through_newline=r['total'], first=sites(reference),
                             trimmed=sites(trimmed), counts=freq.tolist(),
                             same=same, inside=inside, overlap=overlap)
            row = [tag.capitalize(), k, r['total'], overlap, int(trimmed[16].sum()),
                   same, inside, int((freq > 0).sum())]
            summary.append(row)
            print(*row, sites(trimmed))
    rows = []
    for z, h, role in np.argwhere(sum(data.values()) > 0):
        row = [z, h, ROLES[role], *[v[z, h, role] for v in data.values()]]
        print(*row)
        rows.append(row)
    write('stability', summary)
    write('frequency', rows)
    (HERE/'selection_results.json').write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
