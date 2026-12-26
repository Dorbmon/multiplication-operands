"""Free arithmetic from a constant reference and separately indexed value tables."""
import time,sys
import torch
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from interchange import hooks
from panel import DEV
from fixed_plan import SITES,BACKGROUNDS,grid,plan

def source(att):return att.v_norm if hasattr(att,'v_norm')else att.v_proj

def lookups(s,bs):
    indices=SITES[s.key]
    def collect(rows,side):
        out={i:[]for i in indices}
        for j in range(0,len(rows),bs):
            part=rows[j:j+bs]
            # Only the requested prefix is ever tokenized.
            texts=[s.prefix+(str(n) if side=='left' else f'{n}*{b}')for n,b in part]
            tokens=torch.tensor([s.bos+s.encode(t)for t in texts],device='cuda')
            assert tokens.size(1)==(s.r-1 if side=='left' else s.r+1)
            def capture(h,i):
                if side=='left':v=h[:,-2:].flatten(2)
                else:v=h[:,-1:].flatten(2)
                out[i].append(v.float().clone())
            with hooks() as add:
                for i in indices:add(source(s.layers[i].self_attn),lambda m,a,h,i=i:capture(h,i))
                s.m.model(tokens,use_cache=False)
        return {i:torch.cat(xs)for i,xs in out.items()}
    L=collect([(n,None)for n in range(10,100)],'left')
    R=collect([(n,b)for n in range(10,100)if n//10 in DEV and n!=23 for b in range(1,10)],'right')
    results={}
    group=[x-1 for x in sorted(DEV)]
    average=(1.-torch.eye(10,device='cuda'))/9.
    for i in indices:
        t,u=L[i].view(9,10,2,-1).unbind(2)
        # Causality implies a common tens input within each row.
        assert torch.equal(t,t[:,:1].expand_as(t))
        means=u[group].mean(0)
        # The diagonal of average is zero, so no requested unit enters
        # either row mean for a held-out tens.
        add=(average@u)+means-(average@means)
        results[i]=dict(pair=L[i],mean=torch.stack([t,means.expand_as(u)],2).flatten(0,1),
                  add=torch.stack([t,add],2).flatten(0,1),right=R[i].view(29,9,-1).mean(0))
    return results

class Constant:
    def __init__(self,s,tables):
        self.s=s
        self.data=tables
        self.plan=plan(s.key)
        self.labels=list(self.plan)
        self.k={k:j for j,k in enumerate(self.labels)}
        self.modes={i:[(self.k[label],a[i])for label,a in self.plan.items()if i in a]for i in tables}
    def group(self,x):return x.unflatten(0,(len(self.labels),self.n))
    def values(self,i,h):
        a=self.s.r
        x=self.group(h.clone())
        orig=x.shape
        z=x.flatten(3)
        # At R and earlier positions no edit has propagated, even after
        # an earlier site was changed at E or at the generated queries.
        assert torch.equal(z[:,:,:a+1],z[:1,:,:a+1].expand_as(z[:,:,:a+1]))
        z[self.k['sham'],:,a-3:a+1]=z[0,:,a-3:a+1]
        tab=self.data[i]
        for j,mode in self.modes[i]:
            if mode!='right':
                name=mode if mode in ('mean','add')else 'pair'
                z[j,:,a-3:a-1]=tab[name][self.nums-10]
            if mode!='left':z[j,:,a]=tab['right'][self.mult-1]
        return z.view(orig).flatten(0,1)
    def output(self,args):
        z=self.group(args[0].clone())
        z[1:,:,:self.s.e]=z[0,:,:self.s.e]
        return (z.flatten(0,1),)
    def run(self,anchor,part):
        s=self.s
        self.n=len(part)
        self.nums,self.mult=torch.tensor(part,device='cuda').T
        ids=s.batch([anchor]).repeat(len(self.labels)*self.n,1)
        assert torch.equal(ids,ids[:1].expand_as(ids))
        with hooks() as add:
            for i in self.data:
                att=s.layers[i].self_attn
                add(source(att),lambda m,a,h,i=i:self.values(i,h))
                add(att.o_proj,lambda m,args:self.output(args),pre=True)
            out=decode(s,ids)
        y=self.group(out)
        assert torch.equal(y[0],y[1]) and torch.equal(y[0],y[0,:1].expand_as(y[0]))
        return {label:y[j].tolist()for j,label in enumerate(self.labels)}

def decode(s,ids):
    for _ in range(4):
        t=s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1)
        ids=torch.cat([ids,t[:,None]],1)
    return ids[:,-4:]

@torch.inference_mode()
def main(key,bs):
    torch.set_float32_matmul_precision('highest')
    s=followup_model(key)
    lookup_bs=90
    engine=Constant(s,lookups(s,lookup_bs))
    rows=grid()
    o=dict(meta=s.meta(),cases=rows,sites=SITES[key],plan=engine.plan,bs=bs,lookup_bs=lookup_bs,backgrounds=BACKGROUNDS,ids={})
    stage=Resume(key+"_fixed",o,["fixed_input","fixed_plan"])
    for label,anchor in BACKGROUNDS.items():
        for j in range(0,len(rows),bs):
            # Pad the final batch to the same shape for every table index.
            part=rows[j:j+bs]
            chunk=part+[part[0]]*(bs-len(part))
            for k,t in stage(label+str(j),lambda:engine.run(anchor,chunk)).items():
                o['ids'].setdefault(label+'_'+k,[]).extend(t[:len(part)])
            print(key,label,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    # Clean baseline is a distinct pass after all intervention predictions.
    for j in range(0,len(rows),bs):
        part=rows[j:j+bs]
        cells=part+[part[0]]*(bs-len(part))
        o['ids'].setdefault('native',[]).extend(decode(s,s.batch(cells))[:len(part)].tolist())
    archive(key+'_fixed',o)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
