"""The response of a single cached read and the three remaining sublayers."""
import gzip,json,time,base64,hashlib
import numpy as np
import torch
from plan import ROOT,DATA,DEV,grid,Fit,DIM
from receiver_plan import rows,READ
from receiver import Trial,Model,NEW,codebook,metadata,Resume,archive,chunks,rotate_half
from alphabet import centers,compress
from depth_plan import MODULES,settings

def normalized(x):return x.float()

class Diagnostic(Trial):
    def basis(self):
        gamma=self.s.m.model.norm.weight.float()
        w=self.s.m.lm_head.weight[15:25].float()
        rank=torch.arange(10,device='cuda',dtype=torch.float32)-4.5
        self.direction=gamma*(rank@w)/(rank@rank)
        self.eps=self.s.m.model.norm.variance_epsilon
        self.heads=list(READ)
        self.beta_key=torch.tensor(self.beta[:,:64],device='cuda',dtype=torch.float32)
        self.beta_value=torch.tensor(self.beta[:,128:],device='cuda',dtype=torch.float32)
        self.checks=[]
    def project_output(self,x):
        z=x[:,-1].float()
        return (z@self.direction).double()
    def rotation(self,k):return k*self.cos.float()+rotate_half(k)*self.sin.float()
    def inputs(self,b,add,mode,change,stats):
        box={}
        def entry(m,a,kw):box['rope']=kw['position_embeddings']
        def query(m,a,h):
            c,s=box['rope']
            q=h.view(self.n,1,14,64).transpose(1,2)
            box['q']=(q*c[:,None]+rotate_half(q)*s[:,None])[:,self.heads,0].float()
        att=self.s.layers[22].self_attn
        def edit(mod,args):
            q=box['q']
            p=b.past.layers[22]
            e=b.r+1
            k=p.keys[:,0].float()
            v=p.values[:,0].float()
            logits=(q@k.transpose(-1,-2))*att.scaling
            other=logits.clone()
            other[:,:,e]=-torch.inf
            u=other.softmax(-1)@v
            odds=logits[:,:,e]-torch.logsumexp(other,-1)
            prob=odds.sigmoid()
            vec=v[:,e:e+1]
            if mode=='calibration':
                self.attention=prob.clone()
                return
            dv=change[:,None,128:]
            dk=self.rotation(change[:,:64,None].transpose(1,2))
            effect=(q*dk).sum(-1)*att.scaling
            after=(odds+effect).sigmoid()
            # Log-odds identity. The first term moves attention mass among
            # existing positions. The second moves the content read at E.
            a=(after-prob)[:,:,None]*(vec-u)
            c=after[:,:,None]*dv
            delta=a+c
            alternate=logits.clone()
            alternate[:,:,e]+=effect
            f=alternate.softmax(-1)
            explicit=(f-logits.softmax(-1))@v+f[:,:,e,None]*dv
            if stats:
                def sq(x):return x.square().sum((1,2),dtype=torch.float64)
                self.checks.append(torch.stack([sq(delta),sq(delta-explicit),sq(a),sq(c)],1))
            if mode=='original':delta=torch.zeros_like(delta)
            elif mode=='key':delta=a
            elif mode=='value':delta=prob[:,:,None]*dv
            elif mode=='averaged':delta=self.weight[:,:,None]*dv
            elif mode=='constant':
                delta=self.weight[:,:,None]*self.linear
            elif mode=='constant_key':
                delta=a+self.weight[:,:,None]*self.linear
            elif mode=='flip':delta=-delta
            else:assert mode=='exact'
            y=args[0].clone()
            g=y[:,-1].view(self.n,14,64)
            g[:,self.heads]=(g[:,self.heads].float()+delta).to(g.dtype)
            return (y,)
        add(att,entry,pre=True,with_kwargs=True)
        add(att.q_proj,query)
        add(att.o_proj,edit,pre=True)

    def calibrate(self):
        self.basis()
        def run(b,add):
            if b.i==1:self.inputs(b,add,'calibration',None,False)
        y=self.source.run(run,steps=2)
        assert torch.equal(y,self.clean[:,:2])
        return self.attention.cpu().numpy(),self.h

    def run(self,native,coefficient,delta,mode,mask=7):
        raw={}
        capture=mask==7 and mode in ('original','exact')
        self.linear=self.beta_value[:,None,:]*torch.as_tensor(coefficient,device='cuda',dtype=torch.float32)[:,None,None]
        change=torch.tensor(delta,device='cuda',dtype=torch.float32)
        def config(b,add):
            if b.i>0 and self.code is not None:b.value_edge(add,self.code)
            if b.i!=1:return
            self.inputs(b,add,mode,change,capture)
            if capture:
                def before(m,a):
                    raw['skip']=self.project_output(a[0])
                def first(m,a,h):
                    raw['A22']=self.project_output(h)
                add(self.s.layers[22],before,pre=True)
                add(self.s.layers[22].self_attn.o_proj,first)
            mods=[self.s.layers[22].mlp,self.s.layers[23].self_attn.o_proj,self.s.layers[23].mlp]
            def response(j,h):
                tag=MODULES[j]
                if mode=='original':self.reference[tag]=h.clone()
                if not (mask&(1<<j)):return self.reference[tag]
                if capture:raw[tag]=self.project_output(h)
                return h
            for j,m in enumerate(mods):add(m,lambda m,a,h,j=j:response(j,h))
            if capture:
                def norm(m,a):
                    last=a[0][:,-1].float()
                    raw['final']=self.project_output(a[0])
                    raw['gain']=(last.square().mean(-1)+self.eps).rsqrt().double()
                add(self.s.m.model.norm,norm,pre=True)
        y,z=self.source.run(config,steps=2 if native else 4,log=True)
        assert torch.equal(y[:,0],self.clean[:,0])
        return dict(ids=y.tolist(),logits=z[:,1].tolist(),raw={k:q.tolist()for k,q in raw.items()})
    def test(self,kind,alphabet,weights):
        self.reference={}
        self.basis()
        self.weight=torch.tensor(weights[self.h],dtype=torch.float32,device='cuda')
        native=kind=='native'
        p=settings(native)
        d={}
        if not native:
            complete=self.old+self.graph_shift()
            t=self.amplitude(complete-self.mu)[:,0]
            z=compress(alphabet,t,2)
        for sign in ([-1,1]if native else [1]):
            if native:
                scale=np.full(self.n,sign*50.)
                change=self.beta*scale[:,None]
            else:
                scale=z-self.amplitude(self.old-self.mu)[:,0]
                change=self.mu+z[:,None]*self.beta-self.old
            # Capture the reference at identical input, before any clamp.
            result=d[str(sign)]={}
            result['original']=self.run(native,scale,change,'original')
            for label,spec in p.items():
                if label=='original':continue
                result[label]=self.run(native,scale,change,spec['formula'],spec['mask'])
            result['check']=self.checks[-1].tolist()
        return d

@torch.inference_mode()
def main():
    a=DATA/'original.json.gz'
    q=json.load(gzip.open(a))
    s=Model()
    book=codebook(s)
    train=[f for f in grid()if f[0]//10 in DEV]
    bank=np.frombuffer(base64.b64decode(q['training']),dtype='<f4').reshape(-1,DIM).astype(float)
    fit=Fit(train,bank)
    alphabet=centers(bank)
    prob,group=zip(*[Diagnostic(s,fit,u,book,q['edges']).calibrate()for u in chunks(train,100)])
    p,h=np.vstack(prob),np.concatenate(group)
    assert p.shape==(215,len(READ))and len(h)==215
    weights=np.stack([p[h==j].mean(0)if j in h else p.mean(0)for j in range(10)])
    obj=dict(meta=metadata(),prob=p.tolist(),first=h.tolist(),weights=weights.tolist(),order=MODULES,bs=100,groups={})
    stamp=hashlib.sha256(a.read_bytes())
    for f in ['alphabet','plan','receiver','receiver_plan','depth','depth_plan','intervene']:
        stamp.update((ROOT/(f+'.py')).read_bytes())
    for tag in ('original','new'):
        if tag=='new':
            del s
            s=Model(NEW)
        for kind in ('native','test'):
            key=tag+'_'+kind
            ps=rows(kind)
            out=obj['groups'][key]=dict(prefix=s.prefix,rows=ps,settings=settings(kind=='native'),parts=[])
            stage=Resume('coord_depth_'+key,dict(meta=obj['meta'],trial=out,sha=stamp.hexdigest(),weights=obj['weights']),[])
            for i,part in enumerate(chunks(ps,100)):
                f=lambda:Diagnostic(s,fit,part,book,q['edges']).test(kind,alphabet,weights)
                out['parts'].append(stage(i,f))
                print(key,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'depth.json.gz',obj)
if __name__=='__main__':main()
