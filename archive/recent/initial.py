"""Transport or interrupt the effect of the first MLP in all six checkpoints."""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from scoring import Scores,rank_heads,load
from interchange import hooks
from panel import sample

class Early:
    def __init__(self,s):
        self.s=s
        dev=Scores(load(s.key+'_dev'))
        self.i=dev.select()['full']
        assert self.i==dev.select()['edge'] and self.i>0
        selected=rank_heads(dev,Scores(load(s.key+'_heads')))[self.i]
        self.pair=selected['order'][:2]
        self.rest=selected['order'][2:]
        self.names=['clean','target','alt','sham','M0','A0','block','fixed','restore',
                'through','through_pair','stop','stop_pair','natural']
        # Only the restricted head sets need references with the same
        # generated tokens. R, an earlier query, never sees generated tokens.
        self.labels=self.names+['through_ref','stop_ref']
        self.idx={k:i for i,k in enumerate(self.labels)}
        self.m0=['M0','stop','stop_pair','stop_ref']
        self.which={'through':'M0','through_pair':'M0','stop':'clean','stop_pair':'clean','natural':'target'}
    def group(self,x):return x.unflatten(0,(len(self.labels),self.n))
    def first(self,h,kind):
        z=self.group(h.clone())
        r=self.s.r
        k=self.idx
        if kind=='M0':
            for v in self.m0:z[k[v],:,r]=z[1,:,r]
            z[k['fixed'],:,r]=z[2,:,r]
            z[k['restore'],:,r]=z[0,:,r]
        else:z[k[kind],:,r]=z[1,:,r]
        if kind=='M0':z[k['sham'],:,r]=z[0,:,r]
        return z.flatten(0,1)
    def at_value(self,h):
        z=self.group(h.clone())
        k=self.idx
        r=self.s.r
        for label,donor in self.which.items():z[k[label],:,r]=z[k[donor],:,r]
        return z.flatten(0,1)
    def at_output(self,h):
        z=self.group(h.clone())
        k=self.idx
        s=self.s
        # Before R all recipient positions are identical. For R itself use
        # the unedited output in the corresponding original or M0 branch.
        for label in self.which:
            ref='M0' if label.startswith('stop')else'clean'
            z[k[label],:,s.r]=z[k[ref],:,s.r]
        y=z.unflatten(-1,(-1,s.layers[self.i].self_attn.head_dim))
        for name in ['stop','through']:
            y[k[name+'_pair'],:,s.e:,self.rest]=y[k[name+'_ref'],:,s.e:,self.rest]
        return (z.flatten(0,1),)
    def generate(self,rows):
        s=self.s
        k=self.idx
        self.n=len(rows)
        base=s.batch([(n,b)for n,b,d in rows])
        alt=s.batch([(n,d)for n,b,d in rows])
        x=base.repeat(len(k),1)
        t=self.group(x)
        t[1]=alt
        t[2]=s.batch([(24,d)for n,b,d in rows])
        t[k['restore']]=alt
        for name,i in k.items():
            if name not in ('target','alt','restore'):assert torch.equal(t[i],base)
        with hooks()as add:
            l=s.layers[0]
            out=l.linear_attn.out_proj if hasattr(l,'linear_attn')else l.self_attn.o_proj
            add(out,lambda m,a,h:self.first(h,'A0'))
            add(l.mlp,lambda m,a,h:self.first(h,'M0'))
            add(l,lambda m,a,h:self.first(h,'block'))
            att=s.layers[self.i].self_attn
            add(att.v_norm if hasattr(att,'v_norm')else att.v_proj,lambda m,a,h:self.at_value(h))
            add(att.o_proj,lambda m,a:self.at_output(a[0]),pre=True)
            for _ in range(4):
                y=self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for name in ['stop','through']:y[k[name+'_ref']]=y[k[name+'_pair']]
                x=torch.cat([x,y.flatten()[:,None]],1)
        ids=self.group(x)[:,:,s.e+1:]
        assert torch.equal(ids[0],ids[k['sham']])
        return {name:ids[k[name]].tolist()for name in self.names}

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    exp=Early(s)
    rows=sample('test')
    o=dict(meta=s.meta(),bs=bs,site=exp.i,pair=exp.pair,pairs=rows,ids={})
    stage=Resume(key+'_initial',o,['initial','scoring'])
    for j in range(0,len(rows),bs):
        y=stage(j,lambda:exp.generate(rows[j:j+bs]))
        for k,v in y.items():o['ids'].setdefault(k,[]).extend(v)
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_initial',o)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
