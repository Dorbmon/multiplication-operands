"""Freeze one value table per input digit, then freely generate all three digits."""
import sys,time
import torch
from batches import Resume
from short_sequence import followup_model
from runtime import archive
from scoring import load,Scores,rank_heads
from panel import rectangles,DEV
from interchange import hooks

def lookup(s,att,bs):
    mod=att.v_norm if hasattr(att,'v_norm') else att.v_proj
    def values(facts,stop):
        vals=[]
        for part in range(0,len(facts),bs):
            ids=s.batch(facts[part:part+bs])[:,:stop+1].contiguous()
            with hooks() as add:
                def save(m,a,y):vals.append(y[:,-1].float().flatten(1).clone())
                add(mod,save)
                s.m.model(ids,use_cache=False)
        assert len(torch.cat(vals))==len(facts)
        return torch.cat(vals)
    # Physically truncate the prefix at the desired position. The factors
    # used to fill the template beyond that point never reach the network.
    t=values([(10*a,1) for a in range(1,10)],s.r-3)
    u=values([(10*a+z,1) for a in sorted(DEV) for z in range(10)],s.r-2)
    left=[n for n in range(10,100) if n//10 in DEV and n!=23]
    r=values([(n,b) for n in left for b in range(1,10)],s.r)
    return t,u.view(3,10,-1).mean(0),r.view(29,9,-1).mean(0)

class Experiment:
    def __init__(self,s,i,choice,lookup_bs):
        self.s=s
        self.i=i
        self.att=s.layers[i].self_attn
        self.rest=choice['order'][2:]
        self.r=s.r
        self.e=s.e
        self.t,self.u,self.v=lookup(s,self.att,lookup_bs)
        v=self.v-self.v.mean(0)
        # First eight centered prototypes generate the full centered span.
        self.basis=torch.linalg.qr(v[:8].double().T).Q.float()
        self.spectrum=torch.linalg.svdvals(v.double()).tolist()
        assert self.spectrum[7]>1e-5*self.spectrum[0]
        assert self.spectrum[8]<1e-4*self.spectrum[7]
        self.random=[]
        for seed in [104,105,106]:
            g=torch.Generator(device='cpu').manual_seed(seed)
            self.random.append(torch.linalg.qr(torch.randn(len(self.basis),8,generator=g,dtype=torch.float64)).Q.float().cuda())
        self.names=['B','X','Y','J','sham','same_right','right','table_R','span','complement',
               'rand0','rand1','rand2','left','table_L','joint','left_mean','right_mean','tables','key','pair','pair_ref']
        self.k={h:l for l,h in enumerate(self.names)}
    def grouped(self,x):return x.unflatten(0,(len(self.names),self.n))
    def key(self,m,a,y):
        z=self.grouped(y.clone())
        l=slice(self.r-3,self.r-1)
        z[self.k['key'],:,l]=z[self.k['X'],:,l]
        return z.flatten(0,1)
    def values(self,m,a,y):
        k=self.k
        z=self.grouped(y.clone()).flatten(3)
        l=slice(self.r-3,self.r-1)
        r=self.r
        z[k['sham'],:,l]=z[0,:,l]
        z[k['sham'],:,r]=z[0,:,r]
        z[k['same_right'],:,r]=z[1,:,r]
        for name in ['left','joint','right_mean','key']:z[k[name],:,l]=z[1,:,l]
        for name in ['right','joint','left_mean','key']:z[k[name],:,r]=z[2,:,r]
        for name in ['table_L','left_mean','tables','pair','pair_ref']:z[k[name],:,l]=self.L
        for name in ['table_R','right_mean','tables','pair']:z[k[name],:,r]=self.R
        src=z[0,:,r].float()
        delta=z[2,:,r].float()-src
        code=(delta@self.basis)@self.basis.T
        z[k['span'],:,r]=src+code
        z[k['complement'],:,r]=src+(delta-code)
        for j,p in enumerate(self.random):
            u=(delta@p)@p.T
            matched=u*code.norm(dim=-1,keepdim=True)/u.norm(dim=-1,keepdim=True).clamp_min(1e-10)
            z[k[f'rand{j}'],:,r]=src+matched
        return z.reshape(y.shape)
    def out(self,m,a):
        z=self.grouped(a[0].clone())
        z[4:,:,:self.e]=z[0:1,:,:self.e]
        y=z.unflatten(-1,(-1,self.att.head_dim))
        y[self.k['pair'],:,self.e:,self.rest]=y[self.k['pair_ref'],:,self.e:,self.rest]
        return (z.flatten(0,1),)
    def generate(self,part):
        self.n=len(part)
        s=self.s
        n,b,m,d=torch.tensor(part,device='cuda').T
        self.L=torch.stack([self.t[m//10-1],self.u[m%10]],1)
        self.R=self.v[d-1]
        facts=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]))
        x=s.batch(facts[0]).repeat(len(self.k),1)
        for j in range(1,4):self.grouped(x)[j]=s.batch(facts[j])
        with hooks() as add:
            att=self.att
            add(att.k_norm if hasattr(att,'k_norm') else att.k_proj,self.key)
            add(att.v_norm if hasattr(att,'v_norm') else att.v_proj,self.values)
            add(att.o_proj,self.out,pre=True)
            for _ in range(4):
                y=self.grouped(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                # All heads except the two right heads need an unaltered
                # left-table trajectory with the pair's own answer history.
                y[self.k['pair_ref']]=y[self.k['pair']]
                x=torch.cat([x,y.flatten()[:,None]],1)
        ids=self.grouped(x)[:,:,s.e+1:]
        assert torch.equal(ids[0],ids[4])
        return {h:ids[j].tolist() for h,j in self.k.items() if h!='pair_ref'}

@torch.inference_mode()
def main(key,bs):
    torch.set_float32_matmul_precision('highest')
    s=followup_model(key)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    choice=rank_heads(dev,Scores(load(key+'_heads')))[i]
    obj=Experiment(s,i,choice,90)
    cases=rectangles()
    out=dict(meta=s.meta(),site=i,choice=choice,bs=bs,spectrum=obj.spectrum,cases=cases,ids={})
    stage=Resume(key+"_codes",out,["factor_codes","scoring"])
    for j in range(0,len(cases),bs):
        ids=stage(j,lambda:obj.generate(cases[j:j+bs]))
        for k,v in ids.items():out['ids'].setdefault(k,[]).extend(v)
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_codes',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
