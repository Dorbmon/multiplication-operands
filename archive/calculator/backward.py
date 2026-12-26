"""A check for joint contributions missed by forward selection of individual heads."""
import torch,time,sys
from later import Restricted,read
from upper import ROOT,prepare,Model,metadata,archive
from evaluate import chunks
from backward_plan import group,search,verify,NEW
from compact_plan import hits
from plan import LAYERS,grid

def pick_heads(engine,bs):
    dev=grid('dev')
    out=dict(meta=metadata(),reads=engine.chosen,bs=bs,subsets=[],steps=[])
    for mask in range(128):
        out['subsets'].append(engine.restrict(dev,bs,group(mask)))
        if mask%16==0:print('subsets',mask,time.ctime(),flush=True)
    assert out['subsets'][127]==read('later')['full'] and out['subsets'][0]==read('later')['start']
    def evaluate(j,name,heads):
        if j==len(out['steps']):
            print('steps',j,len(heads),time.ctime(),flush=True)
            out['steps'].append({})
        pred=engine.restrict(dev,bs,heads)
        out['steps'][j][name]=pred
        return pred
    pick,chosen,path,summary=search(dev,out['subsets'],evaluate)
    print('selected',pick,len(chosen),chosen,path[-2:],flush=True)
    out.update(pick=pick,selected=chosen,path=path,plans=verify(chosen,pick))
    archive(ROOT/'data'/'backward.json.gz',out)
    return out

def verify_choice(engine,bs,spec,tag):
    test=grid('test')
    selected=tuple(map(tuple,spec['selected']))
    plans=verify(selected,spec['pick'])
    baseline=[]
    match=[]
    for part in chunks(test,bs):
        y,z=engine.native(part)
        baseline.extend(y.tolist())
        match.extend(z.tolist())
    assert baseline==match
    ids={'native':baseline,'validation':match}
    for name,p in plans.items():
        if name=='token':
            engine.heads={i:tuple(h for j,h in selected if i==j)for i in LAYERS[1:]}
            engine.active=LAYERS
            engine.mode='token'
            z=[]
            for part in chunks(test,bs):
                rows=torch.tensor(part,device='cuda')
                z.extend(engine.run(rows,inputs={16:engine.chosen},slots='token',receive=engine.receive).tolist())
        else:z=engine.restrict(test,bs,**p)
        print(tag,name,len(hits(test,z)),time.ctime(),flush=True)
        ids[name]=z
    archive(ROOT/'data'/f'pruned_{tag}.json.gz',dict(meta=metadata(),bs=bs,plans=plans,rows=test,reads=engine.chosen,
             prefix=engine.model.prefix,ids=ids))

@torch.inference_mode()
def main(bs,tasks):
    for label in ['original','new']:
        if label not in tasks and not (label=='original' and 'search' in tasks):continue
        s=Model() if label=='original'else Model(NEW)
        engine=Restricted(s,prepare(s),bs)
        if label=='original' and 'search'in tasks:pick_heads(engine,bs)
        if label in tasks:verify_choice(engine,bs,read('backward'),label)
        del engine,s
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2:])
