"""Score equal-width panels and keep the two widths paired in every comparison."""
import json
import sys

import numpy as np

from measure import table,count
from role_report import intervals,fmt,SHORT,SYMBOL
from scheme import MODELS,load
from same_width_plan import ROOT,KEYS,OPS,PREFIX,OPTIONS,PREFERENCE,plans,samples,fact

LABEL={'mixed':'Mixed','two':'Two','three':'Three'}
MODES=('redirect','head','sum')


def read(parts,rows,meta,bs,ref=None):
    plan=plans()
    n=len(rows)
    assert [len(p['ids']) for p in parts]==[min(bs,n-i) for i in range(0,n,bs)]
    def col(key):return np.concatenate([p[key] for p in parts])
    codes=np.asarray(meta['numbers'])[:,0]
    labels=np.asarray([[[fact(k,a,j)[1] for j in (b,d)] for k in OPS] for a,b,d in rows])
    assert np.array_equal(codes[labels-10],col('labels'))
    gold=np.stack((codes[labels-10],np.full_like(labels,198)),-1)
    base,x,z=map(col,('ordinary','ids','size'))
    assert x.shape==(n,3,len(plan),2) and base.shape==(n,3,2,2) and z.shape==(n,3,2,6)
    for t in (base,x):
        assert np.issubdtype(t.dtype,np.integer) and t.min()>=0 and t.max()<100352
    for k,shape in [('margin',(3,len(plan))),('magnitude',(3,8)),('cos',(8,3,3)),('alpha',(3,40))]:
        m=col(k)
        assert m.shape==(n,*shape) and np.isfinite(m).all()
    assert np.isfinite(z).all() and z.min()>0
    norm=np.abs(z[...,[0,2]]/z[...,4:]-1)
    assert norm.max()<1e-4
    check={k:max(p[k] for p in parts) for k in ('rebuild','worst')}
    assert max(check.values())<.001
    check['head_error']=float(norm[...,0].max())
    check['sum_error']=float(norm[...,1].max())
    idx=list(plan).index
    for k in ('base','sham','all','M','P'):
        ref_id=base[:,:,0] if k in ('base','sham') else x[:,:,idx('native_'+k)]
        check[k]=count((x[:,:,idx(k)]!=ref_id).any(-1))
    if ref is not None:
        assert ref['rows']==rows and ref['meta']['numbers']==meta['numbers']
        check['endpoints']=count((base!=np.concatenate([p['ordinary'] for p in ref['parts']])).any(-1))
        old=np.concatenate([p['ids'] for p in ref['parts']])
        labels=[k for k in plan if k in ref['plan']]
        assert len(labels)==16 and all(list(plan[k])==ref['plan'][k] for k in labels)
        check['replay']={k:count((x[:,:,idx(k)]!=old[:,:,list(ref['plan']).index(k)]).any(-1))
                         for k in labels}
    solved=(base==gold).all((2,3))
    y=(x==gold[:,:,1:2]).all(-1)
    return dict(check=check,solved=solved,hits={k:y[:,:,idx(k)] for k in plan},norms=z)


def summarize(key):
    raw=load(key,'same_width')
    m=raw['meta']
    assert (m['name'],m['revision'])==MODELS[key][:2] and key==raw['key']
    assert m['dtype']=='float32' and not m['tf32'] and m['attention']=='math' and m['prefix']==PREFIX
    assert m['numbers'][90:]==m['answers'] and m['nl']==[198]
    assert len(set(np.asarray(m['numbers'])[:,0]))==len(m['numbers'])==990
    assert raw['plan']=={k:list(v) for k,v in plans().items()} and tuple(raw['plan'])==tuple(plans())
    assert tuple(raw['ops'])==OPS and raw['rows']==samples() and tuple(raw['results'])==tuple(samples())
    result={}
    parts={k:read(raw['results'][k],rows,m,raw['bs'],load(key,'roles') if k=='mixed' else None)
           for k,rows in raw['rows'].items()}
    both=parts['two']['solved'].all(1)&parts['three']['solved'].all(1)
    for k,p in parts.items():
        left,b,d=np.asarray(raw['rows'][k]).T
        if k=='three':left=left-100
        assert (left[::2]==left[1::2]).all() and (b[::2]==d[1::2]).all()
        sol=p['solved']
        assert (sol[::2]==sol[1::2]).all()
        sub=dict(all=np.ones(len(sol),bool),common=sol.all(1))
        if k!='mixed':
            sub.update(both=both,hard=both&(b!=1)&(d!=1),hard_all=(b!=1)&(d!=1))
        status=result[k]=dict(check=p['check'],eligible=sol.sum(0).tolist(),sets={})
        for label,keep in sub.items():
            st=status['sets'][label]=dict(n=count(keep),left=len(set(left[keep])),operations={})
            if not keep.any():continue
            effect=intervals(left[keep])
            for j,op in enumerate(OPS):
                h={a:v[keep,j].astype(int) for a,v in p['hits'].items()}
                contrasts={'M-P':h['M']-h['P'],'noP-noM':h['noP']-h['noM']}
                for pair in ('M','P'):
                    for mode in MODES:contrasts[pair+'-'+mode]=h[pair]-h[pair+'_'+mode]
                # Compare the reversal on exactly the same questions, avoiding
                # post-selection on success of either route.
                if k=='three':
                    g={a:v[keep,j].astype(int) for a,v in parts['two']['hits'].items()}
                    for a,c in [('M','P'),('noP','noM')]:
                        contrasts[a+'-width']=h[a]-h[c]-g[a]+g[c]
                z=p['norms'][keep,j]
                st['operations'][op]=dict(scores={a:int(v.sum()) for a,v in h.items()},
                  contrasts={a:effect(v) for a,v in contrasts.items()},
                  ratio=np.median(z[...,[1,3]]/z[...,[0,2]],axis=0).tolist())
        print(key,k,{label:st['n'] for label,st in status['sets'].items()},
              {op:[v['scores'][a] for a in OPTIONS] for op,v in status['sets']['common']['operations'].items()})
    return result


def main(partial=False):
    result={}
    checks,counts,other,routes,paired,sizes,width=[],[],[],[],[],[],[]
    for key in KEYS:
        if partial and not (ROOT/'data'/f'{key}_same_width.json.gz').exists():continue
        res=result[key]=summarize(key)
        for k,v in res.items():
            family=SHORT[key]
            prefix=[family,LABEL[k]]
            c=v['check']
            checks.append([*prefix,*[f"{c[a]*1e6:.2f}" for a in ('rebuild','worst','head_error','sum_error')],
                     sum(c[a] for a in ('base','sham')),sum(c[a] for a in ('M','P','all')),
                     c.get('endpoints','--'),sum(c['replay'].values()) if 'replay' in c else '--'])
            for name,s in v['sets'].items():
                group={'all':'All','common':'Six','both':'Twelve','hard':'Hard','hard_all':'Raw'}
                for j,(op,p) in enumerate(s['operations'].items()):
                    tag=[*prefix,SYMBOL[op]]
                    a=p['scores']
                    if name!='all' or k!='mixed':
                        r=[*tag,group[name],s['n'],s['left'],*[a[t] for t in ('all','M','P','noM','noP','four','other')]]
                        (counts if name in ('common','both','hard') else other).append(r)
                    if name!=('common' if k=='mixed' else 'both'):continue
                    routes.append([*tag,s['n'],*[a[t] for t in ('M','M_redirect','M_head','M_sum','P','P_redirect','P_head','P_sum')]])
                    sizes.append([*tag,*[f"{t:.3f}" for pair in p['ratio'] for t in pair]])
                    for a,z in p['contrasts'].items():
                        row=[*tag,a,z['gains'],z['losses'],fmt(z['difference']),*map(fmt,z['ci'])]
                        if a.endswith('-width'):width.append(row)
                        elif a in ('M-P','noP-noM',PREFERENCE[op]+'-head',PREFERENCE[op]+'-sum'):paired.append(row)
            print(key,k,c)
    for tag,body in [('checks',checks),('counts',counts),('other',other),('routes',routes),
                     ('paired',paired),('sizes',sizes),('width',width)]:
        table('same_width_'+tag,body)
    (ROOT/'same_width_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main('--partial' in sys.argv)
