"""Verify identities and score all rows with no selection on model predictions."""
import sys,json
import numpy as np
from design import DATA,ROOT,SITES,RANKS,grid,BACKGROUNDS,PROMPTS,variants,arm,load,name
from scoring import load as baseline

def numbers(a):return int(np.count_nonzero(a))

def evaluate(key,prefix,anchor):
    tag=name(key,prefix,anchor)
    x=load(tag)
    ref=BACKGROUNDS[anchor]
    assert x['reference']==list(ref)
    assert x['grid']==grid()
    assert x['meta']==dict(baseline(key+'_dev')['meta'],prefix=PROMPTS[prefix])
    assert x['lookup_bs']==90
    assert x['roles']==json.loads(json.dumps(variants(key)))
    assert x['site']==list(SITES[key])and list(x['roles'])==list(x['runs'])
    digits=np.array(x['meta']['digits'])
    left,right=np.array(grid()).T
    products=left*right
    truth=np.array([int(str(t)[0])for t in products])
    full=products>=100
    keep=full&(right!=ref[1])
    assert numbers(full)==398 and np.all(left!=ref[0])
    target=digits[truth]
    small=~full
    def hits(vec):
        return dict(strict=numbers(keep&vec),all=numbers(vec),hundreds=numbers(full&vec),
                    two=numbers(small&vec))
    groups,rows=np.unique(left[keep],return_inverse=True)
    rng=np.random.default_rng(13773)
    random=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),10000)
    def difference(a,b):
        v=(a.astype(int)-b.astype(int))[keep]
        sample=(random@np.bincount(rows,weights=v))/(random@np.bincount(rows))
        return dict(gain=numbers(v>0),loss=numbers(v<0),avg=float(v.mean()),
                    interval=np.quantile(sample,[.025,.975]).tolist())
    ans=dict(sizes=hits(np.ones(len(left),dtype=bool)),native=hits(np.array(x['clean'])==target),
             groups=len(groups),roles={})
    def inspect(r,direct):
        a=np.asarray(r['direct'if direct else'ids'])
        logits=np.asarray(r['direct_logits'if direct else'logits'])
        assert a.shape==target.shape and a.min()>=0
        assert logits.shape==(len(a),10)and np.isfinite(logits).all()
        is_digit=np.isin(a,digits)
        assert np.array_equal(digits[logits[is_digit].argmax(1)],a[is_digit])
        true=logits[np.arange(len(a)),truth]
        logits[np.arange(len(a)),truth]=-np.inf
        margin=true-logits.max(1)
        v=a==target
        return v,dict(hits(v),margin=float(margin[keep].mean()),digit=numbers(is_digit&keep))
    clean=x['runs']['pair']['background']
    mixed={}
    for key,entry in x['runs'].items():
        assert entry['background']==clean
        r=entry['results']
        assert list(r)==arm(key)
        g=entry['geometry']
        if key=='pair':
            assert all(r['background'][k]==[clean['id']]*len(left)for k in ['direct','ids'])
            assert 0<=g['center']<=1.0001 and 0<=g['linear']<=g['1']+1.e-6
            assert np.all(np.diff([0.]+[g[str(k)]for k in RANKS]+[1.0001])>=0)
        live={}
        direct={}
        controls={}
        for n,w in r.items():
            controls[n],live[n]=inspect(w,False)
            _,direct[n]=inspect(w,True)
        mixed[key]=controls['mix']
        out=dict(geometry=g,live=live,direct=direct,
             contrasts={n:difference(controls['mix'],z)for n,z in controls.items()})
        ans['roles'][key]=out
    ans['heads']={n:difference(mixed['pair'],x)for n,x in mixed.items()}
    return ans

def tables(result):
    def save(fn,rows):
        p=ROOT.parent/'tables'/('isolated_'+fn+'.tex')
        p.write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows))
    summary=[]
    order=[]
    weights=[]
    for key in SITES:
        for p in PROMPTS:
            for a,(n,b)in BACKGROUNDS.items():
                q=result[name(key,p,a)]
                order.append(q)
                row=['2.5'if key=='q25'else'3.5','O'if p=='original'else'F',f'$ {n}'+r'\times '+str(b)+'$']
                v=q['roles']['pair']
                g=v['geometry']
                weights.append(row+[f'{g[k]:.3f}'for k in ['center','linear',*map(str,RANKS)]])
                y=v['live']
                ci=v['contrasts']['center']
                summary.append(row+[q['sizes']['strict'],q['native']['strict']]+[
                  y[t]['strict']for t in ('joint','sum','mix','center','scale','pre','only')]
                   +[ci['gain'],ci['loss']]+[f'{u*100:.1f}'for u in ci['interval']])
    save('core',summary)
    save('size',weights)
    lines=[]
    labels=dict(sum='Add',mix='Mix',joint='Joint',center='No interaction',scale='No int., scaled',
              pre='Before gate',only='Write only',background='Unchanged',left='Left alone',
              right='Right alone',skip='Skip only',pure='Interaction only',within='Cross only',
              minus='Negate cross',reverse='Negate int.',match='Add, scaled',left_g='Left gate',
              right_g='Right gate',rotate='Rotate',linear='One scalar',linear_scale='Scalar, scaled')
    for k in RANKS:
        for v in ['rank','omit']:labels[v+str(k)]=v.capitalize()+' '+str(k)
    assert set(labels)==set(arm('pair'))
    for t in arm('pair'):
        row=[labels[t]]
        for q in order:
            r=q['roles']['pair']
            row+=[r[h][t]['strict'] for h in ['live','direct']]
        lines.append(row)
    save('changes',lines)
    heads=[]
    for k in variants('q25'):
        row=[dict(pair='Pair',first='First',second='Second',rest='Rest',all='All',small='H10,H11')[k]]
        for q in order:
            if k not in q['roles']:row+=['--']*2
            else:
                h=q['roles'][k]['live']
                row.extend([h[t]['strict']for t in ('mix','center')])
        heads.append(row)
    save('reads',heads)

def main(partial=False):
    out={}
    for k in SITES:
        for p in PROMPTS:
            ref=None
            for a in BACKGROUNDS:
                tag=name(k,p,a)
                if partial and not (DATA/(tag+'.json.gz')).exists():continue
                z=out[tag]=evaluate(k,p,a)
                current=load(tag)['clean']
                if ref is not None:assert current==ref
                ref=current
                q=z['roles']['pair']
                print(tag,z['sizes']['strict'],z['native']['strict'],
                       [q['live'][w]['strict']for w in ['joint','sum','mix','center','scale','pre','only']],
                       [x['live']['mix']['strict']for x in z['roles'].values()])
    if len(out)==8:tables(out)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main('--partial'in sys.argv)
