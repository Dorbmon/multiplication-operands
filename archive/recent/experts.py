"""Separate the route, expert input and gated shared MLP in Qwen4 M32."""
import sys
import time
import torch
from batches import Resume
from interchange import hooks
from runtime import Model,archive
from groups_plan import SITE,RECEIVER,singles
from panel import sample
from cross import tuples

# Bit 0 switches selected experts and their weights. Bit 1 switches
# the input to all selected experts. Bit 2 switches the shared path.
ROUTE=1
INPUT=2
SHARED=4

class Branches:
    def __init__(self,s,opposed=False):
        self.s=s
        self.opposed=opposed
        self.mlp=s.layers[RECEIVER].mlp
        assert self.mlp.gate.top_k==8 and self.mlp.gate.num_experts==256
        self.records={}
        self.edited=[]
        self.mates=[]
        if opposed:
            self.keys=['clean','target','A','B']
            for donor in ['A','B']:
                source=self.keys.index(donor)
                for mask in range(8):
                    self.records[len(self.keys)]=(mask,0,source)
                    self.keys.append(donor+str(mask))
        else:
            self.keys=['clean','target','value']
            self.edited.append(2)
            for background in [0,1]:
                for mask in range(8):
                    j=len(self.keys)
                    base,change=(j,j+1) if not background else (j+1,j)
                    self.edited.append(change)
                    self.mates.append((j,j+1))
                    self.records[j]=(mask,base,change)
                    self.keys+=['b'+str(background)+'m'+str(mask),'ref'+str(j)]
        self.bases=[j for j,(mask,b,c) in self.records.items()if mask==0]
        self.changed=[j for j,(mask,b,c) in self.records.items() if mask==7]
        self.movement={}
        for bit in (ROUTE,INPUT,SHARED):
            pairs=[(j,c if mask&bit else b) for j,(mask,b,c) in self.records.items()]
            self.movement[bit]=tuple(map(list,zip(*[(j,t) for j,t in pairs if j!=t])))
        self.matches=[(j,c if mask==7 else b)for j,(mask,b,c)in self.records.items()if mask in (0,7) and j!=(c if mask else b)]
        self.names=[k for k in self.keys if not k.startswith('ref')]

    def group(self,x):return x.unflatten(0,(len(self.keys),self.n))

    def move(self,x,bit):
        # The argument is flattened over all sequence positions by the
        # actual SparseMoeBlock. All source tensors here are untouched.
        b=x.view(len(self.keys),self.n,self.steps,-1)
        z=b.clone()
        i,j=self.movement[bit]
        z[i,:,self.s.e:]=b[j,:,self.s.e:]
        return z.view_as(x)

    def inputs(self,m,args):
        h,idx,weights=args
        assert idx.shape==weights.shape and idx.shape[-1]==8
        self.route=idx.view(len(self.keys),self.n,self.steps,8)[:,:,self.s.e].clone()
        self.weight=weights.view(len(self.keys),self.n,self.steps,8)[:,:,self.s.e].clone()
        return self.move(h,INPUT),self.move(idx,ROUTE),self.move(weights,ROUTE)

    def validate(self,m,args,h):
        v=self.group(h)
        for i,j in self.matches:
            # All three inputs from one state must reproduce its native write.
            assert torch.equal(v[i,:,self.s.e:],v[j,:,self.s.e:]),(self.keys[i],self.keys[j])

    def value(self,m,args,h):
        y=self.group(h.clone())
        y[self.edited,:,self.s.r]=y[1,:,self.s.r]
        return y.flatten(0,1)

    def restore(self,m,args):
        y=self.group(args[0].clone())
        y[self.edited,:,self.s.r]=y[0,:,self.s.r]
        return (y.flatten(0,1),)

    def run(self,rows):
        self.n=len(rows)
        s=self.s
        prompts=[s.batch([(q[0],q[1]) for q in rows]),s.batch([(q[0],q[2]) for q in rows])]
        if self.opposed:
            prompts+=[s.batch([(q[3],q[2]) for q in rows]),s.batch([(q[4],q[1]) for q in rows])]
        x=prompts[0].repeat(len(self.keys),1)
        self.group(x)[:len(prompts)]=torch.stack(prompts)
        route={}
        with hooks() as add:
            if not self.opposed:
                a=s.layers[SITE].self_attn
                add(a.v_norm if hasattr(a,'v_norm') else a.v_proj,self.value)
                add(a.o_proj,self.restore,pre=True)
            add(self.mlp.experts,self.inputs,pre=True)
            for m in [self.mlp.shared_expert,self.mlp.shared_expert_gate]:add(m,lambda m,a,h:self.move(h,SHARED))
            add(self.mlp,self.validate)
            for t in range(1 if self.opposed else 4):
                self.steps=x.shape[1]
                scores=s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
                y=self.group(scores.argmax(-1))
                if t==0:
                    for j in range(4 if self.opposed else 3):
                        route[self.keys[j]]=self.route[j].tolist()
                        route[self.keys[j]+'_weight']=self.weight[j].tolist()
                if not self.opposed:
                    for j,b in self.mates:y[b]=y[j]
                x=torch.cat([x,y.flatten()[:,None]],1)
        ids=self.group(x)[:,:,s.e+1:]
        out={k:ids[self.keys.index(k)].tolist()for k in self.names}
        if self.opposed:assert out['A0']==out['B0']==out['clean']
        else:assert out['b0m0']==out['clean'] and out['b1m7']==out['value']
        return out,route

@torch.inference_mode()
def main(mode,bs):
    assert mode in ['opposed','free','pilot','pilot_opposed']
    singles()
    s=Model('q4')
    opposed=mode.endswith('opposed')
    obj=Branches(s,opposed)
    rows=tuples() if opposed else sample('test')
    if mode.startswith('pilot'):rows=rows[:bs]
    out=dict(meta=s.meta(),mode=mode,site=SITE,receiver=RECEIVER,cases=rows,bs=bs,ids={},route={})
    stage=Resume("q4_experts_"+mode,out,["experts","groups_plan","scoring"])
    for j in range(0,len(rows),bs):
        ids,route=stage(j,lambda:obj.run(rows[j:j+bs]))
        for k,values in ids.items():out['ids'].setdefault(k,[]).extend(values)
        for k,values in route.items():out['route'].setdefault(k,[]).extend(values)
        print(mode,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if not mode.startswith('pilot'):archive('q4_experts_'+mode,out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
