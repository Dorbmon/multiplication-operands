"""Pass one signed number from the equals sign while generating freely."""
import sys,time,gzip,json,hashlib,base64
import numpy as np
import torch
from plan import ROOT,DATA,DEV,grid,Fit,continuations
sys.path.insert(0,str(ROOT.parent/'links'))
from relay import State,codebook,Model,metadata,Batch,READ,chunks,archive,rotate_half
from graph import NEW
from recent.batches import Resume

def pack(x):
    z=np.asarray(x,dtype='<f4')
    assert np.isfinite(z).all()
    return base64.b64encode(z.tobytes()).decode()

def raw(k,v,c,s):
    # Undo the position rotation pairwise. This is an analysis transform,
    # always reversed before inserting keys into the actual cache.
    k=k.float()
    c=c.float()
    s=s.float()
    u=(k*c-rotate_half(k)*s)/(c.square()+s.square())
    return torch.cat((u.flatten(1),v[:,0].float()),1).cpu().numpy()

def ordinary(s):
    data=[]
    for rows in chunks(grid(),100):
        b=Batch(s,rows)
        b.run(steps=1)
        p=b.past.layers[22]
        c,d=s.m.model.rotary_emb(p.keys,torch.tensor([[b.r+1]],device='cuda'))
        data.append(raw(p.keys[:,:,b.r+1],p.values[:,:,b.r+1],c[:,0,None],d[:,0,None]))
    return np.vstack(data)

class Test:
    def __init__(self,s,fit,ps,book,edges):
        exp=self.r=State(s,ps,book,edges)
        self.rows=ps
        self.fit=fit
        self.old=exp.b['k22'],exp.b['v22']
        self.new=exp.d['k22'],exp.d['v22']
        v,k=exp.estimate()
        self.approx=k,v
        self.n=len(ps)
        def change(item):
            return raw(*item,exp.cos,exp.sin).astype(float)-raw(*self.old,exp.cos,exp.sin)
        self.actual=change(self.new)
        self.graph=change(self.approx)
        h=exp.clean[:,0].cpu().numpy()-15
        self.h=np.where((h>0)&(h<10),h,0)
        self.changes=fit.changes(ps,self.h,self.actual,self.graph)

    def edit(self,delta):
        k,v=self.old
        x=torch.as_tensor(delta,device=k.device,dtype=torch.float32)
        first=x[:,:128].reshape(self.n,2,64)
        dk=first*self.r.cos.float()+rotate_half(first)*self.r.sin.float()
        w=v.clone()
        w[:,0]=(v[:,0].float()+x[:,128:]).to(v.dtype)
        return (k.float()+dk).to(k.dtype),w

    def answer(self,kv=None,step=None,use_right=True):
        exp=self.r
        def setup(b,add):
            if b.i==0:return
            if use_right:b.value_edge(add,exp.code)
            if kv is None:return
            if step is None or b.i==step:
                k,v=kv
                b.past.layers[22].keys[:,:,b.r+1]=k
                b.value_edge(add,v,heads=READ,offset=1,layer=22)
            else:
                b.past.layers[22].keys[:,:,b.r+1]=self.old[0]
        return exp.source.run(setup,steps=4)

    def evaluate(self):
        exp=self.r
        z={'clean':exp.clean,'target':exp.target}
        z['right']=self.answer()
        z['same']=self.answer(self.old)
        z['sham']=self.answer(self.old,use_right=False)
        assert torch.equal(z['right'],z['same']) and torch.equal(z['clean'],z['sham'])
        z['E_only']=self.answer(self.new,use_right=False)
        z['K_only']=self.answer((self.new[0],self.old[1]))
        z['V_only']=self.answer((self.old[0],self.new[1]))
        for name,change in self.changes.items():
            kv=self.edit(change)
            if name in ('natural','graph'):
                # Direct controls do not use the coordinate reconstruction.
                real=self.new if name=='natural' else self.approx
                assert torch.equal(real[1][:,0],kv[1][:,0])
                assert (real[0].float()-kv[0].float()).abs().max()<1e-4
                z[name+'_actual']=self.answer(real)
            z[name]=self.answer(kv)
            if name in ('natural_p','graph_p'):
                z[name+'_tens']=self.answer(kv,1)
                z[name+'_units']=self.answer(kv,2)
                z[name+'_alone']=self.answer(kv,use_right=False)
        for k,x in z.items():
            if k!='target':assert torch.equal(x[:,0],z['clean'][:,0])
        return dict(ids={k:x.tolist()for k,x in z.items()},actual=pack(self.actual),graph=pack(self.graph))

@torch.inference_mode()
def main(tags,bs=100,pilot=False):
    s=Model()
    book=codebook(s)
    base=ordinary(s)
    dev=[n//10 in DEV for n,b in grid()]
    train=[z for z,q in zip(grid(),dev)if q]
    fit=Fit(train,base[dev])
    pairs=continuations('test')
    edges=json.load(gzip.open(ROOT.parent/'circuit/data/selection.json.gz'))['edges']
    core=hashlib.sha256()
    for src in ['coordinate/plan.py','coordinate/intervene.py','links/relay.py','circuit/engine.py',
                'circuit/graph.py','circuit/grid.py','circuit/circuit_test.py']:
        core.update((ROOT.parent/src).read_bytes())
    for tag in tags:
        assert tag in ['original','new']
        if tag=='new':
            del s
            s=Model(NEW)
            data=ordinary(s)
        else:data=base
        record=dict(meta=metadata(),tag=tag,prefix=s.prefix,training=pack(base[dev]),rows=grid(),bs=bs,
                    ordinary=pack(data),pairs=pairs,edges=edges,heads=READ,groups=[])
        stage=Resume('coordinate_'+tag,dict(record,source=core.hexdigest()),[])
        for j,ps in enumerate(chunks(pairs,bs)):
            f=lambda:Test(s,fit,ps,book,edges).evaluate()
            result=f()if pilot else stage(j,f)
            record['groups'].append(result)
            print(tag,j,len(result['ids']),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:return
        archive(DATA/(tag+'.json.gz'),record)
if __name__=='__main__':
    args=sys.argv[1:]
    main([t for t in ['original','new'] if t in args]or ['original','new'],pilot='pilot'in args)
