"""Score all 256 read combinations and the fixed-size layer comparisons."""
from collections import defaultdict
from math import comb
import json
import sys
import numpy as np

from chain_report import parse, count, same, label
from cutset_report import verify, fmt, alternative
from eight_design import panels, which
from settings import HERE, ROOT, development, test, snapshot

Z = np.arange(256)
WIDTH = np.array([i.bit_count() for i in range(256)])
H7, H8 = 1 << 1, 1 << 4
THREE = sum(1 << i for i in (5, 6, 7))
SIX = 255 - H7 - H8
CHECK = {'0':'constant', '255':'b8', 'block16_4':'b4', 'all':'all',
         'all_no78':'all_no78', 'only16':'all_only16', 'only78':'all_only78',
         'drop16':'all_drop16'}


def load(tag, plans, heads, require_cpu=True):
    obs = snapshot('eight_'+tag)
    rows = development() if tag == 'dev' else test()
    verify(obs, tag)
    assert obs['names'] == heads and obs['rows'] == rows
    assert obs['alternatives'] == {k: which(x) for k, x in plans.items() if '_' in k and x.sum() < 10}
    assert list(obs['results']) == list(plans)
    ids = {}
    exact = {}
    cache = {}
    goals = [label(n*b) for n, b in rows]
    for k, use in plans.items():
        o = obs['results'][k]
        assert cache.setdefault(use.tobytes(), o) == o
        ids[k] = parse(o, len(rows))
        exact[k] = same(ids[k], goals)
    diffs = []
    if require_cpu or (HERE/'data'/f'cutset_{tag}.json.gz').exists():
        cpu = snapshot('cutset_'+tag)
        for name in ('prefix', 'mean', 'right', 'source'):
            assert cpu['meta'][name] == obs['meta'][name]
        common = {'all':cpu['all']} if tag == 'dev' else {k:cpu['results'][v] for k, v in CHECK.items()}
        for k, r in common.items():
            diff = np.array(r['ids']) != obs['results'][k]['ids']
            ref = parse(r, len(rows))
            diffs.append([tag.capitalize(), k.replace('_','.'), len(rows), count(diff.any(1)),
                          count(~same(ids[k], ref)), count(same(ref, goals)), count(exact[k])])
    assert len(set(ids['0'])) == 1
    for k in Z:
        use = plans[str(k)]
        # The same input token can receive slightly different rounding at
        # the edge of a compute tile. Check all resulting discrete answers.
        if use[..., 3].any() and use[..., :2].any():
            continue
        seen = {}
        for (n, b), y in zip(rows, ids[str(k)], strict=True):
            key = (n if use[..., :2].any() else 0, b if use[..., 3].any() else 0)
            assert seen.setdefault(key, y) == y
    print(tag, 'distinct', len(cache), 'checks', diffs)
    return exact, diffs


def improvements(plans):
    dev = snapshot('cutset_dev')
    cost = np.asarray(dev['cost']).sum(0)
    indices = np.indices((24, 14))
    def evaluate(use):
        pick = use @ (1 << np.arange(4))
        return float(cost[indices[0], indices[1], pick].sum())
    score = {k:evaluate(x) for k, x in plans.items()}
    # Independent recurrence over the 14 heads of a block, plus the constant
    # error from the 23 other blocks. Compare every chosen objective.
    for b in range(24):
        a = np.zeros_like(cost, dtype=bool)
        a[:, :, 0] = True
        a[b] = True
        optimum = alternative(cost, a, 8)[0]
        for k in (4, 8):
            np.testing.assert_allclose(score[f'block{b}_{k}'], optimum[k], atol=1.e-10)
    z, h, m = np.indices((24, 14, 16))
    r = (z == 16) & (m >= 8)
    for k, ok in [('outside', (z != 16) | (m == 0)), ('no7', ~r | (h != 7)),
                  ('no8', ~r | (h != 8)), ('neither', ~r | ((h != 7) & (h != 8)))]:
        optimum = alternative(cost, ok, 8)[0]
        for size in (4, 8):
            np.testing.assert_allclose(score[f'{k}_{size}'], optimum[size], atol=1.e-10)
    return {k:100*(1-r/score['0']) for k, r in score.items()}


def effects(curves):
    ans = np.zeros(8)
    for i in range(8):
        for w in range(8):
            js = Z[((Z & (1<<i)) == 0) & (WIDTH == w)]
            assert len(js) == comb(7, w)
            ans[i] += (curves[js+(1<<i)] - curves[js]).mean()/8
    assert np.isclose(ans.sum(), curves[-1]-curves[0])
    return ans


def estimate(draws, delta, indices):
    num = np.bincount(indices, weights=delta)[draws].sum(1)
    den = np.bincount(indices)[draws].sum(1)
    return [fmt(100*delta.mean()), *map(fmt, np.quantile(100*num/den, [.025, .975]))]


def main(partial):
    plans, heads = panels()
    quality = improvements(plans)
    panels_ = {}
    tables = defaultdict(list)
    records = {'heads':heads, 'reduction':quality, 'panels':{}}
    for tag in ('dev', 'original', 'new'):
        if partial and not (HERE/'data'/f'eight_{tag}.json.gz').exists():
            continue
        exact, checks = load(tag, plans, heads, not partial)
        panels_[tag] = exact
        tables['check'].extend(checks)
    if 'new' in panels_:
        panels_['both'] = {k:panels_['new'][k] & panels_['original'][k] for k in plans}
    left, ix = np.unique(np.asarray(test())[:, 0], return_inverse=True)
    ix = ix.reshape(-1)
    draws = np.random.default_rng(444721).integers(len(left), size=(10000, len(left)))
    contexts = Z[(Z & (H7 | H8)) == 0]
    strategy = {}
    for tag, run in panels_.items():
        sym = tag[0].upper()
        counts = {k: count(x) for k, x in run.items()}
        y = np.stack([run[str(i)] for i in Z]).astype(int)
        curve = y.sum(1)
        phi = effects(curve)
        pair = curve[contexts+H7+H8] - curve[contexts+H7] - curve[contexts+H8] + curve[contexts]
        records['panels'][tag] = dict(counts=counts, shares=phi.tolist(), interaction=pair.tolist())
        print(tag, 'shares', np.round(phi, 1), 'range', pair.min(), pair.max())
        for w in range(9):
            js = Z[WIDTH == w]
            if w==4:
                first, second = sorted(js, key=lambda i:-int(curve[i]))[:2]
                add = y[first]-y[second]
                assert first==226 and len(js)==70
                tables['margin'].append([sym,first,curve[first],second,curve[second],
                    count(add>0),count(add<0),int(add.sum())])
            if tag == 'dev':
                strategy[w] = [int(js[curve[js].argmax()]), max(map(int, js), key=lambda i:quality[str(i)])]
            best, local = strategy[w]
            row = [sym, w, len(js), curve[js].min(), fmt(np.median(curve[js])), curve[js].max(),
                   best, curve[best], local, curve[local]]
            print(*row)
            tables['sizes'].append(row)
        for i, name in enumerate(heads):
            j = 1<<i
            tables['heads'].append([sym, i, name, curve[0], curve[j], curve[255-j], curve[255],
                                    curve[255]-curve[255-j], fmt(phi[i])])
        for start in (THREE, SIX):
            a, b, c, d = y[[start, start+H7, start+H8, start+H7+H8]]
            mix = d-b-c+a
            assert mix.sum() == pair[contexts == start].item()
            row = [sym, start, *[v.sum() for v in (a,b,c,d,mix)], pair.min(), pair.max(),
                   count(pair < 0), count(pair == 0), count(pair > 0)]
            tables['pair'].append(row)
            print('right', *row)
            if tag != 'dev':
                for kind, delta in zip(['7','8','7 with 8','8 with 7','Both','Interaction'],
                                       [b-a,c-a,d-c,d-b,d-a,mix], strict=True):
                    tables['paired'].append([sym, start, kind, delta.sum(), *estimate(draws, delta, ix)])
    for k in [*(f'block{i}' for i in range(24)), 'outside', 'no7', 'no8', 'neither']:
        row = [k.replace('block','')]
        for w in (4, 8):
            key = f'{k}_{w}'
            row.extend([f'{quality[key]:.3f}', *[count(run[key]) for run in panels_.values()]])
        print('compare', *row)
        tables['layers'].append(row)
    if partial:
        return
    records['selection'] = strategy
    (HERE/'eight_results.json').write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
    for kind, rows in tables.items():
        (ROOT/'tables'/f'eight_{kind}.tex').write_text(
            ''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows))


if __name__ == '__main__':
    main('--partial' in sys.argv)
