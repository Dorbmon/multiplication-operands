"""Intervene only on the equals signal to three heads on the tens query.

The change in a single cached key renormalizes weights inside these
heads. Compute the exact softmax difference in float32 and add it to
the ordinary heads, leaving the key and value cache itself untouched.
"""
import sys,time,gzip,json,base64,hashlib
import numpy as np
import torch
from plan import ROOT,DATA,DIM,grid,Fit,DEV,CONTROL
from receiver_plan import READ,COMP,STEPS,VALUES,OMIT,pick,names,rows
from intervene import Model,metadata,State,Batch,archive,Resume,raw,rotate_half,codebook,chunks,NEW

class Trial(State):
    def __init__(self,s,fit,part,book,edges):
        # No run on the desired counterfactual. State.estimate and
        # State.observe use a recipient, a digit table and the given graph.
        self.s=s
        self.fit=fit
        self.rows=part
        self.n=len(part)
        self.edges=edges
        self.source=Batch(s,[(p[0],p[1])for p in part])
        self.clean,self.b=self.observe(self.source)
        self.code=None
        if len(part[0])==3:self.code=book[[p[2]-1 for p in part]]
        p=torch.tensor([[self.source.r+1]],device='cuda')
        c,d=s.m.model.rotary_emb(self.b['E22'],p)
        self.cos,self.sin=c[:,0,None],d[:,0,None]
        self.keys,self.values=self.b['k22'],self.b['v22']
        self.old=raw(self.keys,self.values,self.cos,self.sin).astype(float)
        h=self.clean[:,0].cpu().numpy()-15
        self.h=np.where((h>0)&(h<10),h,0)
        self.mu=fit.center[self.h]*fit.scale
        self.beta=fit.betas['p'][self.h]*fit.scale
        self.data={'clean':self.clean}
        self.logits={}
        self.insert('sham',np.zeros_like(self.old),right=False)
        assert torch.equal(self.clean,self.data['sham'])
    def projection(self,x,key='p'):return self.fit.projected(x,self.h,key)
    def amplitude(self,x):
        num=(x*self.beta/self.fit.scale**2).sum(1,keepdims=True)
        den=np.square(self.beta/self.fit.scale).sum(1,keepdims=True)
        return num/den
    def graph_shift(self,mode='graph',drop=None):
        v,k=self.estimate(mode,drop)
        return raw(k,v,self.cos,self.sin).astype(float)-self.old

    def intervene(self,b,add,change,heads):
        m=self.s.layers[22].self_attn
        box={}
        def entry(m,a,kw):box['rope']=kw['position_embeddings']
        def query(m,a,h):
            c,s=box['rope']
            q=h.view(self.n,1,14,64).transpose(1,2)
            y=q*c[:,None]+rotate_half(q)*s[:,None]
            box['q']=y[:,list(heads)].float()
        def adjust(proj,args):
            q=box['q']
            groups=b.group[list(heads)]
            cache=b.past.layers[22]
            e=b.r+1
            K=cache.keys.index_select(1,groups).float()
            V=cache.values.index_select(1,groups).float()
            g=change[:,:128].view(self.n,2,64)
            dk=g*self.cos.float()+rotate_half(g)*self.sin.float()
            dv=torch.zeros((self.n,2,64),device='cuda',dtype=torch.float32)
            dv[:,0]=change[:,128:]
            w=((q@K.transpose(-1,-2))*m.scaling).softmax(-1)
            k=K.clone()
            k[:,:,e]+=dk.index_select(1,groups)
            a=((q@k.transpose(-1,-2))*m.scaling).softmax(-1)
            # (a'-a) V + a'_E delta(v_E)
            diff=((a-w)@V).squeeze(2)+a[:,:,:,e]*dv.index_select(1,groups)
            out=args[0].clone()
            z=out[:,-1].view(self.n,14,64)
            z[:,list(heads)]=(z[:,list(heads)].float()+diff).to(z.dtype)
            return (out,)
        add(m,entry,pre=True,with_kwargs=True)
        add(m.q_proj,query)
        add(m.o_proj,adjust,pre=True)

    def insert(self,name,shift=None,heads=READ,right=True):
        if shift is not None:
            change=torch.as_tensor(shift,dtype=torch.float32,device='cuda')
            assert change.shape==(self.n,DIM)
        def setup(b,add):
            if not b.i:return
            if right and self.code is not None:b.value_edge(add,self.code)
            if b.i==1 and shift is not None:self.intervene(b,add,change,heads)
        y,z=self.source.run(setup,steps=4,log=True)
        assert torch.equal(y[:,0],self.clean[:,0])
        self.data[name]=y
        self.logits[name]=z[:,1].tolist()

    def native(self):
        # Ordinary equations with an intact digit history until the tens query.
        u=self.old-self.mu
        v=self.projection(u)
        add=self.insert
        add('mean',-u)
        add('overall',self.fit.center[0]*self.fit.scale-self.old)
        add('projected',v-u)
        add('omit',-v)
        add('reverse',-u-v)
        for k in ['pc1','pc4','low','high']:add(k,self.projection(u,k)-u)
        index=np.arange(192)
        axes={'p':self.beta,'first':self.beta*(index<64),'value':self.beta*(index>=128)}
        length=np.linalg.norm(self.beta/self.fit.scale,axis=1,keepdims=True)
        for key in ['high','carry','pc1']+['random'+str(i)for i in CONTROL]:
            a=self.fit.axes[key][self.h,0]
            orient=np.sign((a*self.beta/self.fit.scale).sum(1,keepdims=True)) if key=='pc1'else 1.
            axes[key]=a*orient*self.fit.scale*length
        for k,a in axes.items():
            for size in STEPS if k=='p' else [50]:
                for sign in [-1,1]:add(k+str(sign*size),a*(sign*size))

    def paired(self,chosen):
        n,b,d=np.asarray(self.rows).T
        add=self.insert
        add('right')
        step=np.sign(d-b)[:,None]
        if chosen is None:
            for val in VALUES:add('sign'+str(val),self.beta*step*val)
        else:
            change=self.graph_shift()
            v=self.projection(change)
            t=self.amplitude(change)
            assert np.allclose(t*self.beta,v)
            self.amount=t[:,0].tolist()
            add('graph',change)
            add('coord',v)
            add('minus',-v)
            add('digit',self.beta*step*chosen)
            add('sign',self.beta*np.sign(t)*chosen)
            add('wrong_sign',-self.beta*step*chosen)
            add('size',self.beta*step*np.abs(t))
            add('negative',-self.beta*(n*(d-b))[:,None])
            add('true',self.beta*(n*(d-b))[:,None])
            u=self.old-self.mu
            add('mean',-u)
            add('absolute',self.projection(u+change)-u)
            add('preserve',self.projection(u)-u)
            add('absolute_PC',self.projection(u+change,'pc1')-u)
            add('drop',change-v)
            add('without',v,right=False)
            add('only20',self.projection(self.graph_shift('only20')))
            m=np.arange(DIM)<128
            add('K',v*m)
            add('V',v*(~m))
            add('rest',v,COMP)
            add('all',v,tuple(range(14)))
            add('alternate_slope',self.projection(change,'pooled'))
            for i in READ:
                add('head'+str(i),v,(i,))
                add('without'+str(i),v,tuple(j for j in READ if i!=j))
            for i in OMIT:add('omit'+str(i),self.projection(self.graph_shift(drop=i)))
        # Target is scored last and uses its own prompt and cache.
        self.data['target']=Batch(self.s,[(n,d)for n,b,d in self.rows]).run(steps=4)
    def evaluate(self,kind,chosen):
        if kind=='native':self.native()
        else:self.paired(chosen)
        assert set(names(kind))==set(self.data)
        return dict(ids={k:y.tolist()for k,y in self.data.items()},logits=self.logits,
                    amount=getattr(self,'amount',[]))

@torch.inference_mode()
def main(pilot=False):
    s=Model()
    book=codebook(s)
    path=DATA/'original.json.gz'
    original=json.load(gzip.open(path))
    edges=original['edges']
    train=[f for f in grid()if f[0]//10 in DEV]
    fit=Fit(train,np.frombuffer(base64.b64decode(original['training']),dtype='<f4').reshape(-1,DIM))
    digest=hashlib.sha256(path.read_bytes())
    for file in ('coordinate/receiver.py','coordinate/receiver_plan.py','coordinate/plan.py','coordinate/intervene.py',
                 'circuit/engine.py','circuit/graph.py','circuit/circuit_test.py','links/relay.py'):
        digest.update((ROOT.parent/file).read_bytes())
    out=dict(meta=metadata(),heads=READ,edges=edges,bs=100,groups={})
    selection=None
    for tag in ('original','new'):
        if tag=='new':
            del s
            s=Model(NEW)
        for kind in (['dev','test','native']if tag=='original'else ['test','native']):
            data=rows(kind)
            key=tag+'_'+kind
            base=dict(tag=tag,prefix=s.prefix,kind=kind,rows=data,selection=selection,plans=names(kind))
            stage=Resume('coordinate_'+key,dict(base,meta=out['meta'],source=digest.hexdigest()),[])
            d=out['groups'][key]=dict(base,ids={},logits={},amount=[])
            for j,part in enumerate(chunks(data,100)):
                f=lambda:Trial(s,fit,part,book,edges).evaluate(kind,selection['choice'] if selection else None)
                q=f() if pilot else stage(j,f)
                for field in ('ids','logits'):
                    for k,v in q[field].items():d[field].setdefault(k,[]).extend(v)
                d['amount']+=q['amount']
                print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                if pilot:return
            if kind=='dev':selection=pick(d)
    archive(DATA/'receiver.json.gz',out)
if __name__=='__main__':main('pilot'in sys.argv)
