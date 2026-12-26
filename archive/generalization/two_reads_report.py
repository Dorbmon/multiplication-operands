"""Check independent endpoints, then attribute neighboring multiplier gaps."""
import gzip
import json
from math import comb
import numpy as np

from two_reads_plan import ROOT,DATA,BITS,cases,plan,repeat
from across_report import MODELS,PREFIX,columns


def archive():
    raw=json.load(gzip.open(DATA/'q4_two_reads.json.gz'))
    meta=raw['meta']
    assert tuple(raw['bits'])==BITS and raw['plan']==plan() and list(raw['plan'])==list(plan())
    assert raw['rows']==cases() and (meta['name'],meta['revision'])==MODELS['q4']
    assert meta['dtype']=='bfloat16' and meta['experts']=='fixed_groups' and meta['prefix']==PREFIX
    assert not meta['bos'] and len(meta['layers'])==40 and meta['heads']==16
    parts=raw['parts']
    assert [len(p['ids'][0]) for p in parts]==[min(raw['bs'],74-j) for j in range(0,74,raw['bs'])]
    ids=np.concatenate([p['ids'] for p in parts],1)
    logits=np.concatenate([p['scores'] for p in parts],2).transpose(1,2,0,3)
    assert ids.shape==(80,74,5) and logits.shape==(*ids.shape,11)
    assert np.issubdtype(ids.dtype,np.integer) and ids.min()>=0 and ids.max()<248320
    assert np.isfinite(logits).all() and not (logits.astype('<f4').view('<u4')&65535).any()
    lut=np.asarray(meta['digits']+meta['nl'])
    assert len(lut)==11 and np.all(np.diff(lut)>0)
    inside=np.isin(ids,lut)
    assert np.array_equal(ids[inside],lut[logits.argmax(-1)][inside])
    ix=list(plan()).index
    for a,b in repeat().items():
        assert np.array_equal(ids[ix(a)],ids[ix(b)]) and np.array_equal(logits[ix(a)],logits[ix(b)])
    result={k:columns(ids[j],ids[ix('base3')],lut) for j,k in enumerate(plan())}
    return int(inside.sum()),result


def effect(y):
    # Keep by-case differences to estimate uncertainty on any paired comparison.
    assert y.shape==(32,74)
    out=[]
    for j in range(5):
        bit=1<<j
        v=sum((y[i+bit]-y[i])/(5*comb(4,i.bit_count())) for i in range(32) if not i&bit)
        out.append((y[bit]-y[0],y[31]-y[31-bit],v))
    assert np.allclose(sum(x[2] for x in out),y[31]-y[0])
    return out


def write(name,lines):
    (ROOT.parent/'tables'/f'two_reads_{name}.tex').write_text(
        ''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in lines))


def fmt(x):return f'{round(x,1) or 0.:.1f}'


def summarize(valid,result):
    n,d=np.asarray(cases()).T
    assert len(np.unique(n))==74 and np.all(3*n<1000)
    target=n*d
    copy=n
    clean=np.stack([result[f'base{j}'][0]==n*t for j,t in enumerate([1,2,3,d])]).all(0)
    longer=target>=1000
    data=dict(all_tokens=valid,clean=int(clean.sum()),longer=int(longer.sum()),scores={},comparisons={})
    rng=np.random.default_rng(204827)
    indices=rng.integers(len(n),size=(10000,len(n)))
    def contrast(v):
        boot=100*np.mean(v[indices],axis=1)
        return [100*float(v.mean()),*np.quantile(boot,[.025,.975]).tolist()]
    def c(x):return int(np.sum(x))
    for k,(y,first,agree) in result.items():
        hits=y==target
        counts=[c(hits),c(y==n),c(y==2*n),c(y==3*n),c(y<0)]
        assert sum(counts)<=74
        data['scores'][k]=counts+[c(first==np.where(longer,target//1000,target//100)),c(agree),
                                     c(hits&clean),c(hits&longer)]
    controls=[]
    for a in range(3):
        for name in ['none','27','31','both']:
            op=f'base{a}' if name=='none' else f'ref{a}_{name}'
            controls.append([a+1,name,*data['scores'][op]])
    controls.append(['$d$','none',*data['scores']['base3']])
    switches=[]
    for j in range(32):
        switches.append([j,*[(j>>h)&1 for h in range(5)],
                         *[v for x in range(2) for v in data['scores'][f'p{x}_{j}'][:5]]])
    attrib,paired=[],[]
    for label,wanted in [('Goal',target),('Copy',copy)]:
        vectors=[]
        status=data['comparisons'][label]={}
        for x,tag in enumerate(('12','23')):
            y=np.stack([result[f'p{x}_{i}'][0]==wanted for i in range(32)]).astype(int)
            vectors.append(y)
            alloc=effect(y)
            status[tag]={'first':y[0].tolist(),'last':y[31].tolist(),'effects':{}}
            for name,(a,b,avg) in zip(BITS,alloc,strict=True):
                vals=contrast(avg)
                status[tag]['effects'][name]=[c(a),c(b),float(avg.sum()),*vals]
                attrib.append([label,tag,name,c(a),c(b),fmt(avg.sum()),*map(fmt,vals)])
        for label2,y in [('12',vectors[0]),('23',vectors[1]),('Diff.',vectors[0]-vectors[1])]:
            cells=status.setdefault(label2,{})['contrasts']={}
            for name,z in [('All',y[31]-y[0]),('Keys',y[10]-y[0]),('Rest',y[21]-y[0]),
                           ('Last keys',y[31]-y[21]),('Last rest',y[31]-y[10]),
                           ('Interaction',y[31]+y[0]-y[10]-y[21])]:
                cells[name]=[c(z>0),c(z<0),c(z),*contrast(z)]
                paired.append([label,label2,name,*cells[name][:3],*map(fmt,cells[name][3:])])
    return data,{'controls':controls,'switches':switches,'attribution':attrib,'effects':paired}


def main():
    data,tables=summarize(*archive())
    for k,output in tables.items():write(k,output)
    (ROOT/'two_reads.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['all_tokens'],data['clean'],data['longer'])
    for k in ['controls','attribution']:print(k,*tables[k][:13],sep='\n')


if __name__=='__main__':main()
