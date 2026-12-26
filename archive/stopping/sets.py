"""Combinations of cached sites and MLP writes at the third answer query."""
import time
import numpy as np
import torch
from run import Query, Batch, Model, compile, score, metadata, archive
from length_plan import encode, examples, DATA, PROMPTS, TAGS, FIXED, load
import set_plan

def mlps(q, source, predictions, indices):
    """Transfer exactly one MLP output after the second digit."""
    writes = {}
    def collect(b, add):
        for j in indices:
            def store(m, a, h, j=j):
                writes[j] = h.detach().clone()
            add(b.layers[j].mlp, store)
    source.batch.past.crop(source.stop)
    assert score(source.batch.step(source.last, collect)) == source.baseline
    for j in indices:
        q.batch.past.crop(q.stop)
        def configure(b, add):
            add(b.layers[j].mlp, lambda m, a, h: writes[j])
        predictions['mlp'+str(j)] = score(q.batch.step(q.last, configure))

def build(s, rows, choice):
    n,b,m,d = np.array(rows).T
    hist = torch.as_tensor(encode(m*d)[:,:2],device='cuda')
    orig=[(n,b) for n,b,m,d in rows]
    dest=[(m,d) for n,b,m,d in rows]
    ids=lambda eqs: Batch(s,eqs).run(steps=4).tolist()
    out=dict(rows=rows,base=ids(orig),alt=ids(dest))
    src=Query(s,dest,hist)
    q=Query(s,orig,hist)
    p=out['predictions']=dict(target=src.baseline,base=q.baseline)
    def probe(k, sites):
        assert k not in p and len(set(tuple(a) for a in sites))==len(sites)
        p[k]=q.decide(src,sites)
    if choice is None:
        for k,x in set_plan.scan().items():probe(k,x)
        assert p['bits0']==p['base'] and p['bits63']==p['target']
        mlps(q,src,p,range(24))
        choice=set_plan.search(out,probe)
        print('choice',choice,flush=True)
    else:
        mlps(q,src,p,[choice['mlp']])
    for k,x in set_plan.test(choice).items():probe(k,x)
    for mode in ('k','v'):p[mode]=q.decide(src,choice['entries'],mode)
    p['identity']=q.decide(q,choice['entries'])
    assert p['identity']==p['base']
    p['all']=q.decide(src,set_plan.ALL)
    assert p['all']==p['target']
    for i,donor in enumerate(FIXED):
        fixed=Query(s,[donor]*len(rows),hist)
        p[f'fixed{i}']=q.decide(fixed,choice['entries'])
    out['chosen']=choice
    return out

@torch.inference_mode()
def main(bs=180):
    for tag,prefix in zip(TAGS,PROMPTS):
        s=Model(prefix)
        if tag=='original':
            rows=examples('matched','dev')
            o=build(s,rows,None)
            o.update(tag=tag,split='dev',meta=metadata(),prefix=prefix,bs=len(rows))
            archive(DATA/'sets_dev.json.gz',o)
        selection=load('sets_dev')['chosen']
        rows=examples('matched','test')
        parts=[]
        for j in range(0,len(rows),bs):
            parts.append(build(s,rows[j:j+bs],selection))
            print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        out=dict(tag=tag,split='test',meta=metadata(),prefix=prefix,bs=bs,rows=rows,chosen=selection,**compile(parts))
        archive(DATA/('sets_'+tag+'.json.gz'),out)
        del s

if __name__=='__main__':
    main()
