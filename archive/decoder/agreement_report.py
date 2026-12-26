"""Cross-check token histories and compare the two proposed constructions."""
from collections import defaultdict
import json
import sys

import numpy as np

from agreement_design import GRID, LABELS, PROMPTS, panel, coefficients, index, targets
from chain_report import label, count
from cutset_report import fmt
from settings import snapshot, HERE, ROOT
from upper_cpu import REV, DIGEST


def read(tag):
    src = snapshot('agreement_'+tag)
    m = src['meta']
    assert (m['revision'],m['sha256'],m['tag']) == (REV,DIGEST,tag)
    assert m['prefix'] == PROMPTS['original' if tag=='dev' else tag]
    rows = panel(tag)
    assert rows == src['rows'] and tuple(src['labels']) == LABELS
    assert list(map(int,src['layers'])) == list(range(25))
    assert all([n,d,b] == rows[j+1] for j,(n,b,d) in enumerate(rows) if not j%2)
    coefficients(rows)
    bs = src['meta']['batch']
    base = np.asarray(src['base']['ids'])
    assert base.shape == (810,4) and np.isfinite(src['base']['gap']).all()
    plain = base[[index(n,b) for n,b,d in rows]]
    # Independent check on each scalar prediction, including the rival
    # split into one fewer ten and ten additional units.
    t = np.array([targets(n,b,d) for n,b,d in rows])
    n,b,d = np.array(rows).T
    for q in range(2):
        assert np.array_equal(t[:,2+2*q],n*b+(n//10-q)*10*(d-b))
        assert np.array_equal(t[:,3+2*q],n*b+(n%10+10*q)*(d-b))
    assert (np.diff(np.sort(t//10%10,axis=1),axis=1)>0).all()
    assert np.array_equal(t[::2],t[1::2][:,[1,0,3,2,5,4]])
    truth = np.array([[label(y) for y in trial] for trial in t])
    good = (plain==truth[:,0]).all(-1).reshape(-1,2).all(1)
    native = snapshot('cutset_'+tag) if tag != 'dev' and (HERE/'data'/f'cutset_{tag}.json.gz').exists() else None
    def compare():
        if native is None:
            return '--'
        return count((base[[index(n,b) for n,b in native['rows']]] != native['native']['ids']).any(-1))
    ids, terms, identity = [], [], []
    for j in range(25):
        parts = src['layers'][str(j)]
        assert [len(p['ids']) for p in parts] == [
            len(LABELS)*min(bs,len(rows)-k) for k in range(0,len(rows),bs)]
        y,g = (np.concatenate([np.array(p[key]).reshape(6,-1,4) for p in parts],1) for key in ('ids','gap'))
        assert y.shape == g.shape == (6,len(rows),4) and np.isfinite(g).all() and g.min() >= 0.
        assert np.issubdtype(y.dtype,np.integer) and 0 <= y.min() <= y.max() < 151936
        dist = np.concatenate([p['squared'] for p in parts],1)
        assert dist.shape == (3,len(rows)) and np.isfinite(dist).all() and dist.min()>=0.
        err = np.max([p['error'] for p in parts],0)
        diff = count((y[0]!=plain).any(-1))
        if not j:
            assert dist.max() == 0 and (y==y[0]).all()
        assert err.max()<.01
        identity.append([*err.tolist(),diff])
        terms.append(dist)
        ids.append(y)
    ids = np.stack(ids)
    terms = np.stack(terms)
    assert (np.asarray(identity)[:,2] == 0).all()
    checks = [tag.capitalize(),len(rows),len(rows)//2,count(good),len(set(n.tolist())),
              len(set(n[::2][good].tolist())),f'{np.max(np.array(identity)[:,0]):.6f}',
              f'{np.max(np.array(identity)[:,1]):.6f}',max(q[2] for q in identity),compare()]
    return rows,ids,terms,truth,good,checks,identity


def evaluate(y,t):
    def pair(x):
        return x.reshape(25,-1,2).all(2)
    control = t[:,1].copy()
    control[:,2] = t[:,0,2]
    shared = pair((y[:,1]==control).all(-1))
    out = []
    for q in range(2):
        a,b = [y[:,j] for j in (2+2*q,3+2*q)]
        wanted,other = t[:,2+2*q],t[:,4-2*q]
        ma,mb = a==wanted,b==wanted
        out.append(dict(c=shared, a=pair(ma.all(-1)),b=pair(mb.all(-1)),
                        a2=pair(ma[...,:2].all(-1)),b2=pair(mb[...,:2].all(-1)),
                        both=pair((ma&mb).all(-1)),same=pair((a==b).all(-1)),
                        rival_a=pair((a==other).all(-1)),rival_b=pair((b==other).all(-1)),
                        rival=pair(((a==other)&(b==other)).all(-1))))
    return out


def choose(out, good):
    def key(j):
        return count(out['both'][j,good]),count(out['a'][j,good])+count(out['b'][j,good])
    return max(range(25),key=key)


def changes(left,good):
    n,ix = np.unique(left[good],return_inverse=True)
    ix = ix.reshape(-1)
    w = np.random.default_rng(124879).integers(len(n),size=(10000,len(n)))
    den = np.bincount(ix)[w].sum(1)
    def pair(a,b):
        delta = (a.astype(int)-b)[good]
        boot = np.bincount(ix,weights=delta)[w].sum(1)/den
        return [count(delta>0),count(delta<0),fmt(100*delta.mean()),*map(fmt,np.quantile(100*boot,[.025,.975]))]
    return pair


def main(partial=False):
    data = {}
    cross = {}
    tables = defaultdict(list)
    sites = None
    for tag in ('dev',*PROMPTS):
        if partial and not (HERE/'data'/f'agreement_{tag}.json.gz').exists():
            continue
        rows,ids,terms,t,good,check,identity = read(tag)
        print(*check)
        tables['checks'].append(check)
        out = evaluate(ids,t)
        # Exploratory after inspecting which term exchanges recur.
        # The upper endpoints have distinct tens by construction, so a
        # zero change in carry cannot appear among these contrasts.
        n,b,d = np.array(rows[::2]).T
        carry = n%10*d//10 - n%10*b//10
        assert (carry>0).all() and (d>b).all()
        for change in (1,2):
            sub = good & ((carry==1) if change==1 else (carry>1))
            tables['carry'].append([tag.capitalize(),'1' if change==1 else '2--7',count(sub),
                *[count(sub & out[0][k].any(0)) for k in ('a','b','both')]])
        if tag != 'dev':
            cross[tag] = (good, out[0]['both'])
        for j,i in zip(*np.where(out[0]['both']),strict=True):
            row = rows[2*i]
            tables['cases'].append([tag.capitalize(),j,*row,int(carry[i]),*targets(*row)[:4],int(good[i])])
        if tag == 'dev':
            sites = [choose(q,good) for q in out]
            print('selected', sites)
        assert sites is not None
        left = np.array(rows)[::2,0]
        paired = changes(left,good)
        data[tag] = dict(identity=identity,checks=check,counts={},hits={})
        sym = tag[0].upper()
        for q,scores in enumerate(out):
            points = {}
            trial = data[tag]['counts'][q] = {}
            for j in range(25):
                rec = trial[j] = {}
                a,b = terms[j,0].sum(),terms[j,q+1].sum()
                value = float(np.sqrt(b/a)) if a else None
                rec['ratio'] = value
                for name,g in [('All',np.ones_like(good)),('Clean',good)]:
                    rec[name] = sums = {k:count(v[j,g]) for k,v in scores.items()}
                    sums['four'] = count(scores['both'][j,g]&out[1-q]['both'][j,g])
                    assert sums['both']<=min(sums['a'],sums['b'],sums['same'])
                    if j == sites[q]:
                        line = [sym,q,j,name,count(g),*[sums[k] for k in
                            ('c','a2','b2','a','b','both','same','rival_a','rival_b','rival','four')]]
                        tables['summary'].append(line)
                        print('selection',*line)
                keys = ('a','b','both','rival','four')
                tables[f'depth{q}'].append([sym,j,f'{value:.3f}' if value is not None else '--',
                    *[rec['All'][k] for k in keys[:3]],rec['Clean']['c'],*[rec['Clean'][k] for k in keys]])
                if rec['Clean']['both']:
                    points[j] = np.where(scores['both'][j]&good)[0].tolist()
            data[tag]['hits'][q] = points
            print('paired',q,{j:len(v) for j,v in points.items()})
            print('best singles', *[max((trial[j]['Clean'][k],j) for j in range(25)) for k in ['a','b']])
            if tag == 'dev':
                continue
            compare = {k:scores[k][sites[q]] for k in ('a','b','both','rival')}
            for first,second in [('a','b'),('both','rival')]:
                tables['paired'].append([sym,q,first,second,*paired(compare[first],compare[second])])
        if tag != 'dev':
            for k in ('a','b','both'):
                v = [s[k][j] for s,j in zip(out,sites,strict=True)]
                tables['paired'].append([sym,'0-1',k,k,*paired(*v)])
            both = out[0]['both'][sites[0]] & out[1]['both'][sites[1]]
            data[tag]['four_selected'] = [count(both),count(both&good)]
            print('four at selected depths',data[tag]['four_selected'])
    if partial:
        return
    (good0, y0), (good1, y1) = cross['original'], cross['new']
    valid = good0 & good1
    print('matched',count(valid),count(valid & (y0 & y1).any(0)),count(valid & y0.any(0) & y1.any(0)))
    for k,rows in tables.items():
        (ROOT/'tables'/f'agreement_{k}.tex').write_text(
            ''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows))
    (HERE/'agreement_results.json').write_text(json.dumps(
        dict(sites=sites,panels=data),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main('--partial' in sys.argv)
