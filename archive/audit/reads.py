"""Check the local search, full generation and Qwen4 reset with standard Python."""
import gzip
import json
from math import isclose, comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANELS = ('dev', 'original', 'new')
FILES = [f'decoder/data/{key}_{tag}.json.gz' for key in ('cutset', 'eight') for tag in PANELS]
FILES += [f'expert/data/reset_q4_{tag}.json.gz' for tag in ('original', 'fresh')]
TABLES = ('cutset_sensitivity', 'cutset_scores', 'cutset_ablate', 'eight_sizes', 'eight_heads',
          'eight_layers', 'eight_pair', 'reset_matched', 'reset_scores')


def load(key):
    name = f'decoder/data/{key}.json.gz'
    if key.startswith('reset_'):
        name = f'expert/data/{key}.json.gz'
    assert name in FILES
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def table(key):
    assert key in TABLES
    return [[v.strip() for v in line.rstrip(' \\').split('&')]
            for line in (ROOT/'tables'/f'{key}.tex').read_text().splitlines()]


def tokens(number):
    return [15+int(c) for c in str(number)]+[198]


def tests(tag):
    return [[n, b] for n in range(10, 100) for b in range(1, 10)
            if (n//10 in (2,5,8)) == (tag == 'dev') and n != 23 and (n,b) != (67,5)]


def correct(ids, goals):
    return {i for i, (a,b) in enumerate(zip(ids, goals, strict=True)) if a[:len(b)] == b}


def choose(cost, permitted):
    # Retain the optimal path itself. Lexicographic comparison of reversed
    # position masks chooses the smallest mask at the last differing head.
    paths = {0:(0., ())}
    for i, row in enumerate(cost):
        legal = [j for j in range(16) if permitted(*divmod(i,14),j)]
        new = {}
        for j in legal:
            for n, (score, path) in paths.items():
                width = n+j.bit_count()
                if width <= 8:
                    new[width] = min(new.get(width,(float('inf'),())), (score+row[j], (j,)+path))
        paths = new
    out = {}
    for n in (0, 4, 8):
        value, reverse = paths[n]
        reads = [[*divmod(i,14),r] for i,m in enumerate(reversed(reverse))
                 for j,r in enumerate('TUOR') if m & (1<<j)]
        assert len(reads) == n
        out[n] = (100*(1-value/paths[0][0]), reads, list(reversed(reverse)))
    return out


def search():
    d = load('cutset_dev')
    assert d['rows'] == tests('dev') and len(d['cost']) == 4
    costs = [[sum(t[z][h][m] for t in d['cost']) for m in range(16)]
             for z in range(24) for h in range(14)]
    cases = {'all':lambda z,h,m:True, 'outside':lambda z,h,m:z!=16 or not m,
             'no7':lambda z,h,m:z!=16 or h!=7 or m<8, 'no8':lambda z,h,m:z!=16 or h!=8 or m<8,
             'neither':lambda z,h,m:z!=16 or h not in (7,8) or m<8}
    best = {name:choose(costs, fn) for name, fn in cases.items()}
    for b in range(24):
        best[f'block{b}'] = choose(costs, lambda z,h,m:z==b or not m)
    for n in (4, 8):
        assert best['all'][n][2] == d['choices'][f'b{n}']
        print(f'Best {n} reads', best['all'][n][1])
    return best, costs


def separate(tag):
    obj = load('cutset_'+tag)
    assert len(obj['rows']) == 539 and obj['rows'] == tests(tag)
    gold = [tokens(n*b) for n,b in obj['rows']]
    return {k:correct(v['ids'],gold) for k,v in dict(obj['results'],native=obj['native']).items()}


def subsets(tag, best):
    obj = load('eight_'+tag)
    assert obj['rows'] == tests(tag)
    assert obj['names'] == [str(h)+r for z,h,r in best['all'][8][1] if z == 16]
    for k,v in obj['alternatives'].items():
        name, width = k.split('_')
        assert best[name][int(width)][1] == v
    assert len(obj['alternatives']) == 56
    gold = [tokens(n*b) for n,b in obj['rows']]
    return {k:correct(v['ids'],gold) for k,v in obj['results'].items()}


def reset(tag):
    obs = load('reset_q4_'+tag)
    assert len(obs['rows']) == 147 and obs['meta']['digits'] == list(range(15,25))
    assert obs['meta']['nl'] == [198]
    ids = {}
    for j,k in enumerate(obs['names']):
        ids[k] = [t for piece in obs['parts'] for t in piece['ids'][j]]
    prefix, keep, reset = set(), set(), set()
    for i,(n,b,d,m,r,e) in enumerate(obs['rows']):
        for j, pair in enumerate(('mb','md','rb','rd')):
            result = tokens((((m,r)[j//2]*e)//10)*10 + n*(b,d)[j%2]%10)
            a,c = (ids[f'ME_{mode}_{pair}'][i] for mode in ('keep','reset'))
            assert len(a)==len(c)==len(result)==4 and a[:2] == c[:2]
            for s, test in [(prefix,a[:2]==result[:2]), (keep,a==result), (reset,c==result)]:
                if test:
                    s.add((i,j))
    def full(s):
        return sum(all((i,j) in s for j in range(4)) for i in range(147))
    return (len(prefix),len(keep),len(reset),len(reset-keep),len(keep-reset),full(keep),full(reset))


def check():
    best,costs = search()
    names = ('native','all','b4','b8','all_only16','all_drop16','all_only78','all_no78')
    paths = {tag:separate(tag) for tag in PANELS[1:]}
    print('Independent sources', *names, sep='\t')
    for t,v in paths.items():
        print(t, *[len(v[k]) for k in names], sep='\t')
    sets = {tag:subsets(tag,best) for tag in PANELS}
    sets['both'] = {k:sets['original'][k] & sets['new'][k] for k in sets['original']}
    per = {t:{k:len(v) for k,v in rows.items()} for t,rows in sets.items()}
    selected = {}
    for w in range(9):
        candidates = [i for i in range(256) if i.bit_count()==w]
        def score(j):
            choice = [0]*336
            for r,(z,h,p) in enumerate(best['all'][8][1]):
                if j & (1<<r):
                    choice[14*z+h] |= 1 << 'TUOR'.index(p)
            return sum(costs[i][value] for i,value in enumerate(choice))
        selected[w] = [max(candidates, key=lambda j:per['dev'][str(j)]), min(candidates,key=score)]
    print('All subsets, selected by accuracy on development')
    for width, (plan, _) in selected.items():
        print(width, plan, *[v[str(plan)] for v in per.values()], sep='\t')
    resets = {t:reset(t) for t in ('original','fresh')}
    print('Reset', 'Prefix', 'Keep', 'Reset', 'Gain', 'Loss', 'Four kept', 'Four reset', sep='\t')
    for t,v in resets.items():
        print(t,*v,sep='\t')
    # The manuscript is consulted only after the independent calculations.
    for w in (4,8):
        r = next(r for r in table('cutset_sensitivity') if r[:2] == ['All',str(w)])
        for key,j in [('all',2),('outside',4),('no7',6),('no8',7)]:
            assert isclose(float(r[j]),best[key][w][0],abs_tol=.000051)
    for t,v in paths.items():
        code = t[0].upper()
        for k,name in zip(names[:4],('Ordinary','All','4 reads','8 reads'),strict=True):
            r = next(r for r in table('cutset_scores') if r[:2] == [code,name])
            assert int(r[5]) == len(v[k])
            assert int(r[8]) == len(paths['original'][k] & paths['new'][k])
        for r in table('cutset_ablate'):
            if r[0] == code:
                k = 'all' if r[1]=='All' else 'p99900'
                a,b = v[k],v[k+'_'+r[2]]
                assert list(map(int,r[4:8])) == [len(a),len(b),len(b-a),len(a-b)]
    for t,v in per.items():
        code = t[0].upper()
        for r in table('eight_sizes'):
            if r[0] == code:
                w = int(r[1])
                a,b = selected[w]
                assert list(map(int,r[6:])) == [a,v[str(a)],b,v[str(b)]]
        for r in table('eight_heads'):
            if r[0] == code:
                bit = 1 << int(r[1])
                share = sum((v[str(i+bit)]-v[str(i)])/(8*comb(7,i.bit_count()))
                            for i in range(256) if not i & bit)
                assert isclose(float(r[8]),share,abs_tol=.050001)
        for r in table('eight_pair'):
            if r[0] == code:
                start = int(r[1])
                a,b,c,d = [v[str(start+j)] for j in (0,2,16,18)]
                assert list(map(int,r[2:7])) == [a,b,c,d,d-b-c+a]
    for row in table('eight_layers'):
        name = ('block' if row[0].isdigit() else '') + row[0]
        for w,j in [(4,1),(8,6)]:
            assert isclose(float(row[j]),best[name][w][0],abs_tol=.000501)
            assert list(map(int,row[j+1:j+5])) == [v[f'{name}_{w}'] for v in per.values()]
    for t,(p,a,b,g,l,u,v) in resets.items():
        code = t[0].upper()
        r = next(r for r in table('reset_matched') if r[:3]==[code,'Raw','ME'])
        assert [int(r[j]) for j in (3,6,5,7,8)] == [p,a,b,g,l]
        for k,q in [('keep',u),('reset',v)]:
            r = next(r for r in table('reset_scores') if r[:2] == [code,'ME '+k])
            assert int(r[7])==q
    print('Search choices, token counts and manuscript comparisons agree.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without optimization to enable checks.')
    check()
