"""Native, unrestricted generation after changing only the two value reads."""
import sys
import time,hashlib
import torch
from split_plan import DATA,ROOT,SEEDS,SPECS,PROMPTS,TAGS,cases,load,name
from split_engine import Model,Batch,setup,metadata,archive,add_read,difference,divide
from optimize import checksum
from recent.batches import Resume

def settings(train):
    bases={}
    for spec in SPECS:
        for seed in SEEDS:
            for off in range(2):
                k=name(spec,seed,off)
                q=train['fits'][k]
                bases[k]=torch.as_tensor(q['final'],device='cuda')
                key=name(spec,seed,'random')
                if off==0:bases[key]=torch.as_tensor(q['initial'],device='cuda')
                else:assert q['initial']==train['fits'][name(spec,seed,0)]['initial']
    return bases

def arms(delta,bases):
    all_right=delta[:,None,None,:].expand(-1,3,2,-1)
    def binary(bits):return all_right*torch.tensor(bits,device='cuda')[None,:,:,None]
    yield 'null',torch.zeros_like(all_right)
    yield 'all',all_right
    yield 'half',all_right*.5
    controls={'head7':[[1,0]]*3,'head8':[[0,1]]*3}
    for k in [0,3,5,12,15]:
        controls['rule'+str(k)]=[[k&1,(k>>2)&1],[(k>>1)&1,(k>>3)&1],[0,0]]
    for k,bits in controls.items():
        y=binary(bits)
        yield k+'_high',y
        yield k+'_low',all_right-y
    for k,q in bases.items():
        v=divide(delta,q)
        assert torch.allclose(v.sum(1),all_right,atol=4e-6)
        dots=(v[:,0]*v[:,1]).sum(-1)
        ratio=dots.abs()/all_right.square().sum(-1)
        assert ratio.max()<2e-5
        yield k+'_high',v[:,0]
        yield k+'_low',v[:,1]

def build(s,table,rows,bases):
    b=Batch(s,[(n,b)for n,b,d in rows])
    ids=dict(clean=b.run(steps=4).tolist())
    for k,x in arms(difference(table,rows),bases):
        ids[k]=b.run(lambda q,add:add_read(q,add,x),steps=4).tolist()
    assert ids['null']==ids['clean']
    assert ids['head7_high']==ids['head8_low']and ids['head7_low']==ids['head8_high']
    assert ids['rule0_high']==ids['clean']and ids['rule0_low']==ids['all']
    ids['target']=Batch(s,[(n,d)for n,b,d in rows]).run(steps=4).tolist()
    return ids

@torch.inference_mode()
def main(bs=160):
    held=load('bases')
    bases=settings(held)
    s,tab,_=setup()
    assert tab.tolist()==held['table'] and metadata()==held['meta']
    h=hashlib.sha256(checksum().encode())
    h.update((DATA/'bases.json.gz').read_bytes())
    h.update((ROOT/'replay.py').read_bytes())
    for tag in ('dev',*TAGS):
        if tag=='alternate':
            del s
            s=Model(PROMPTS[1])
        ps=cases('dev'if tag=='dev'else'test')
        hdr=dict(meta=metadata(),tag=tag,prefix=s.prefix,rows=ps,bs=bs)
        stage=Resume('factor_split_'+tag,dict(hdr,sha=h.hexdigest()),[])
        result=dict(hdr,ids={})
        for i in range(0,len(ps),bs):
            for k,y in stage(i,lambda:build(s,tab,ps[i:i+bs],bases)).items():
                result['ids'].setdefault(k,[]).extend(y)
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(DATA/(tag+'.json.gz'),result)
if __name__=='__main__':main()
