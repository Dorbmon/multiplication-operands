"""Independent left and right donors with four distinct predictions per digit."""
import time
import sys
import torch
from batches import Resume
from panel import rectangles
from runtime import Model,archive
from scoring import load,Scores,rank_heads
from interchange import hooks

class Factorial:
    def __init__(self,s,i,choice):
        self.s=s
        self.r=s.r
        self.left_start=s.r-1-getattr(s,"left_width",2)
        self.e=s.e
        self.i=i
        self.att=s.layers[i].self_attn
        self.m=s.layers[choice['receiver']].mlp
        self.rest=choice['order'][2:]
        self.mates={'pair':['pair_L'],'block':['block_B'],'insert':['insert_J'],
                    'add':['add_L','add_R','add_B'],'norm':['norm_L','norm_R','norm_B']}
        self.names=['base','X','Y','goal','sham','left','right','joint','pair','block','insert','add','norm']
        self.keys=self.names+sum(self.mates.values(),[])
        self.k={label:j for j,label in enumerate(self.keys)}
        self.joint=['joint','pair','block','add','norm','insert_J']
        self.left=self.joint+['left','pair_L','add_L','norm_L']
        self.right=self.joint+['right','add_R','norm_R']
        self.edits=sorted(set(self.left+self.right+['sham']))
        self.source='v_norm' if hasattr(self.att,'v_norm') else 'v_proj'
    def group(self,h):
        return h.unflatten(0,(len(self.keys),self.n))
    def at_values(self,m,a,h):
        x=self.group(h.clone())
        l=slice(self.left_start,self.r-1)
        k=self.k
        for label in self.left:x[k[label],:,l]=x[k['X'],:,l]
        for label in self.right:x[k[label],:,self.r]=x[k['Y'],:,self.r]
        x[k['sham'],:,l]=x[k['base'],:,l]
        x[k['sham'],:,self.r]=x[k['base'],:,self.r]
        return x.flatten(0,1)
    def at_output(self,m,a):
        k=self.k
        x=self.group(a[0].clone())
        for label in self.edits:x[k[label],:,:self.e]=x[k['base'],:,:self.e]
        y=x.unflatten(-1,(-1,self.att.head_dim))
        r=self.rest
        y[k['pair'],:,self.e:,r]=y[k['pair_L'],:,self.e:,r]
        return (y.flatten(0,1).flatten(-2),)
    def receiver(self,m,a,h):
        k=self.k
        z=self.group(h.clone())
        x=z[:,:,self.e:]
        x[k['block']]=x[k['block_B']]
        x[k['insert']]=x[k['insert_J']]
        for name in ('add','norm'):
            l,r,base=[x[k[key]].float() for key in self.mates[name]]
            delta=(l-base)+(r-base)
            if name=='norm':
                desired=(x[k[name]].float()-base).norm(dim=-1,keepdim=True)
                delta*=desired/delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)
            x[k[name]]=(base+delta).to(h.dtype)
        return z.flatten(0,1)
    def generate(self,part):
        self.n=len(part)
        s=self.s
        k=self.k
        rows=[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]
        # goal has its own clean trajectory and is never referenced by a hook.
        base=s.batch([a[0] for a in rows])
        ids=base.repeat(len(self.keys),1)
        for j in [1,2,3]:self.group(ids)[j]=s.batch([a[j] for a in rows])
        for y,row in zip(self.group(ids)[:4],zip(*rows)):
            assert all(y[i,self.left_start:s.r-1].tolist()==s.encode(str(n)) for i,(n,b) in enumerate(row))
        with hooks() as add:
            add(getattr(self.att,self.source),self.at_values)
            add(self.att.o_proj,self.at_output,pre=True)
            add(self.m,self.receiver)
            for i in range(getattr(s,"answer_steps",4)):
                logits=s.m(ids,use_cache=False,logits_to_keep=1).logits
                y=self.group(logits[:,-1].argmax(-1))
                for target,names in self.mates.items():
                    for label in names:y[k[label]]=y[k[target]]
                ids=torch.cat((ids,y.flatten()[:,None]),1)
        tokens=self.group(ids)[:,:,self.e+1:]
        assert torch.equal(tokens[k['sham']],tokens[k['base']])
        return {label:tokens[k[label]].tolist() for label in self.names}

@torch.inference_mode()
def main(key,bs):
    s=Model(key)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    choice=rank_heads(dev,Scores(load(key+'_heads')))[i]
    trial=Factorial(s,i,choice)
    cases=rectangles()
    out=dict(meta=s.meta(),choice=choice,site=i,bs=bs,cases=cases,ids={},roles=trial.keys)
    stage=Resume(key+"_combine",out,["combine","scoring"])
    for j in range(0,len(cases),bs):
        ids=stage(j,lambda:trial.generate(cases[j:j+bs]))
        for name,y in ids.items():out['ids'].setdefault(name,[]).extend(y)
        print(key,j,len(ids['base']),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_combine',out)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
