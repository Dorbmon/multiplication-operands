"""Local tests of the updates made at M22 and M23 on the tens query."""
import json
import gzip
import time
import hashlib
import numpy as np
import torch

from plan import ROOT,DATA,Fit,DIM
from receiver_plan import rows
from depth import Diagnostic,Model,NEW,codebook,archive,Resume,metadata,chunks,centers,compress
from mix_plan import FRESH,BLOCKS,WIDTH,BASIS,TRAIN,encode,decode,axes,choices,conditions,summary

class Test(Diagnostic):
    def respond(self,delta=None,observe=None,block=None,intervention=None,record=None,native=False):
        if delta is not None:shift=torch.tensor(delta,dtype=torch.float32,device='cuda')
        def config(b,add):
            if b.i>0 and self.code is not None:b.value_edge(add,self.code)
            if b.i!=1:return
            if delta is not None:self.inputs(b,add,'exact',shift,False)
            if observe is not None:
                for j in BLOCKS:
                    layer=self.s.layers[j].mlp
                    def take(m,a,h,j=j):
                        observe[j]=dict(z=a[0].clone(),y=h.clone())
                    add(layer.down_proj,take)
                    for name in ['gate','up']:
                        def source(m,a,h,j=j,key=name):
                            observe[(j,key)]=h.clone()
                        add(getattr(layer,name+'_proj'),source)
            if block is None:return
            ref=self.ref[block]
            m=self.s.layers[block].mlp
            if intervention=='hold':add(m,lambda m,a,h:ref['y'])
            elif intervention in ('gate','up'):
                other='up' if intervention=='gate' else 'gate'
                add(getattr(m,other+'_proj'),lambda m,a,h:self.ref[(block,other)])
            elif intervention in BASIS:
                # Project the change in the write. Norm and all later
                # computations remain the model's own, including argmax.
                def push(m,a,h):
                    pre=ref['y'].float()
                    d=h.float()-pre
                    score=d@self.read.T
                    lift=(score@self.maps[block][intervention])@self.lift.T
                    delta=d-lift if intervention=='rest'else lift
                    return (pre+delta).to(h.dtype)
                add(m,push)
            else:
                activation=self.indices[block][intervention]
                def use(m,a):
                    return (torch.where(activation,a[0],ref['z']),)
                add(m.down_proj,use,pre=True)
        y,z=self.source.run(config,steps=2 if native else 4,log=True)
        assert torch.equal(y[:,0],self.clean[:,0])
        if record is not None:
            record.update(ids=y.tolist(),logits=z[:,1].tolist())

    def development(self):
        self.basis()
        obs=[]
        for sign in (-1,1):
            q={}
            self.respond(sign*50*self.beta,observe=q,native=True)
            obs.append(q)
        return {str(j):dict(z=(obs[1][j]['z'].float()-obs[0][j]['z'].float())[:,0].cpu().numpy(),
                           y=(obs[1][j]['y'].float()-obs[0][j]['y'].float())[:,0].cpu().numpy())for j in BLOCKS}

    def evaluate(self,alphabet,design):
        self.basis()
        self.maps={}
        self.indices={}
        def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
        for j in BLOCKS:
            B,P,_,_=axes(design,j)
            self.maps[j]={k:gpu(v)for k,v in P.items()}
            ids=choices(design,j)
            self.indices[j]={k:torch.tensor(np.isin(np.arange(WIDTH),v),device='cuda')for k,v in ids.items()}
        self.read=gpu(B)
        self.lift=gpu(np.linalg.pinv(B))
        assert (self.read@self.lift-torch.eye(10,device='cuda')).abs().max()<1e-4
        self.ref={}
        out={k:{}for k in ['right','full']}
        complete=self.old+self.graph_shift()
        t=self.amplitude(complete-self.mu)[:,0]
        pos=compress(alphabet,t,2)
        delta=self.mu+pos[:,None]*self.beta-self.old
        self.respond(observe=self.ref,record=out['right'])
        self.respond(delta,record=out['full'])
        for j in BLOCKS:
            for key in conditions():
                target=out[str(j)+'_'+key]={}
                self.respond(delta,block=j,intervention=key,record=target)
        # No run of the other equation before the interventions.
        from intervene import Batch
        target=Batch(self.s,[(n,d)for n,b,d in self.rows]).run(steps=4)
        return dict(result=out,clean=self.clean.tolist(),target=target.tolist(),position=pos.tolist())

def develop(s,fit,book,edges):
    dev=[Test(s,fit,z,book,edges).development()for z in chunks(TRAIN,100)]
    m=s.m
    read=m.lm_head.weight[15:25].float()*m.model.norm.weight.float()
    B=read.cpu().numpy().astype(float)
    data=dict(read=encode(B),weights={},rms={},responses={})
    for j in BLOCKS:
        layer=s.layers[j].mlp
        k=str(j)
        h=np.vstack([a[k]['z']for a in dev]).astype(float)
        assert h.shape==(215,WIDTH)
        w=layer.down_proj.weight.float().cpu().numpy().astype(float)
        data['weights'][k]=encode(B@w)
        data['rms'][k]=encode(np.sqrt(np.mean(h*h,axis=0)))
        data['responses'][k]=encode(np.vstack([a[k]['y']for a in dev]).astype(float)@B.T)
    return data

@torch.inference_mode()
def main():
    a=DATA/'original.json.gz'
    q=json.load(gzip.open(a))
    s=Model()
    book=codebook(s)
    raw=decode(q['training'],215,DIM)
    fit=Fit(TRAIN,raw)
    alphabet=centers(raw)
    design=develop(s,fit,book,q['edges'])
    plan=summary(design)
    obj=dict(meta=metadata(),bs=100,plan=plan,design=design,rows=rows('test'),arms=conditions(),results={})
    digest=hashlib.sha256(a.read_bytes())
    for name in ('depth','receiver','receiver_plan','intervene','plan','mix','mix_plan','alphabet'):
        digest.update((ROOT/(name+'.py')).read_bytes())
    digest.update(json.dumps(design,sort_keys=True).encode())
    for tag,prefix in [('original',None),('new',NEW),('fresh',FRESH)]:
        if prefix:
            del s
            s=Model(prefix)
        part=obj['results'][tag]=dict(prefix=s.prefix,parts=[])
        store=Resume('coord_mix_'+tag,dict(meta=obj['meta'],sha=digest.hexdigest(),prefix=s.prefix,
                          bs=obj['bs'],rows=obj['rows']),[])
        for i,ps in enumerate(chunks(obj['rows'],100)):
            f=lambda:Test(s,fit,ps,book,q['edges']).evaluate(alphabet,design)
            part['parts'].append(store(i,f))
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'mix.json.gz',obj)
if __name__=='__main__':main()
