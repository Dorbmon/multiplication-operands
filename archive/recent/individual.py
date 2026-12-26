"""Effects of one expert in Qwen4 on the full greedy response to an operand edit."""
import sys,time
import torch
from transformers.integrations import moe
from runtime import Model,archive
from interchange import hooks
from batches import Resume
from consensus import capture_terms
from individual_plan import SITE,RECEIVER,EXPERT,arms,setups
from panel import sample

class FreeExpert:
    def __init__(self,s,plan):
        self.s=s
        self.plan=plan
        self.mlp=s.layers[RECEIVER].mlp
        self.keys=['clean','target']
        self.base=[]
        self.edited=[]
        self.combinations=[]
        self.layouts={}
        for group in self.plan:
            for key,(skip,route,expert,when) in arms().items():
                j=len(self.keys)
                self.keys.extend([group+'_'+key,'ref_'+str(j)])
                self.base.append(j+skip)
                self.edited.append(j+1-skip)
                self.combinations.append((j,j+int(route!=skip),j+int(route==skip),expert,when))
                self.layouts.setdefault(group,[]).append((j+skip,j+1-skip))
        self.dest,self.own,self.other,_,_=zip(*self.combinations)
        self.count=len(self.keys)
        self.by_expert=torch.tensor([e if e is not None else -1 for _,_,_,e,_ in self.combinations],device='cuda')
        self.windows=torch.tensor([[when in ('all','E') if i==0 else when in ('all','later')for i in range(4)]
                                   for _,_,_,_,when in self.combinations],device='cuda')
        self.positions=sorted(set(i for d in plan.values() for i in d))

    def branches(self,h):return h.unflatten(0,(self.count,self.n))

    def substitute(self,h,layer):
        z=self.branches(h.clone())
        for key,sites in self.plan.items():
            if layer in sites:
                dest=[q[1]for q in self.layouts[key]]
                z[dest,:,self.s.r]=z[1,:,self.s.r]
        return z.flatten(0,1)

    def head(self,inputs,layer,attention):
        h=self.branches(inputs[0].clone()).unflatten(-1,(-1,attention.head_dim))
        assert h.size(-2)==16
        for key,sites in self.plan.items():
            if layer not in sites:continue
            before,after=map(list,zip(*self.layouts[key]))
            # No intervention at R. The 27 read can be restricted to the
            # four requested heads using an exact matched-history twin.
            h[after,:,self.s.r]=h[before,:,self.s.r]
            rest=[j for j in range(16)if j not in sites[layer]]
            if rest:
                assert layer==SITE
                c=h[after]
                c[:,:,self.s.e:,rest]=h[before][:,:,self.s.e:,rest]
                h[after]=c
        return (h.flatten(-2).flatten(0,1),)

    def save_route(self,m,args,y):
        self.selected=self.shape(y[2])
        self.weights=self.shape(y[1])

    def shared(self,m,args,y):
        if m is self.mlp.shared_expert:self.path=self.shape(y)
        else:self.gate=self.shape(y)

    def shape(self,h):
        return h.view(self.count,self.n,-1,h.size(-1))[:,:,self.s.e:]

    def inject(self,m,args,h):
        # Re-evaluate both inputs on the *same* indices, keep weights
        # fixed, then sum the specified combination of unweighted outputs.
        s=self.s
        width=self.steps
        own=list(self.own)
        other=list(self.other)
        x=self.shape(args[0])
        w=self.weights[own]
        idx=self.selected[own]
        self.record.append((((idx==EXPERT)*w).sum(-1)[:,:,-1]).float().tolist())
        swap=(idx==self.by_expert[:,None,None,None])&self.windows[:,:width,None][:,None]
        vals=torch.cat([x[own],x[other]]).flatten(0,2)
        route=idx.flatten(0,2).repeat(2,1)
        weight=w.flatten(0,2).repeat(2,1)
        with capture_terms()as out:
            baseline=m.experts(vals,route,weight)
        assert len(out)==1
        a,b=out[0].chunk(2)
        z=moe._weighted_sum(torch.where(swap.flatten(0,2)[...,None],b,a),weight.chunk(2)[0])
        shared=torch.sigmoid(self.gate[own])*self.path[own]
        native=baseline.chunk(2)[0].reshape_as(shared)+shared
        source=self.branches(h)[own,:,s.e:]
        assert torch.equal(native,source)
        result=self.branches(h.clone())
        changed=z.reshape_as(shared)+shared
        assert torch.equal(changed[~swap.any(3)],source[~swap.any(3)])
        result[list(self.dest),:,s.e:]=changed
        return result.flatten(0,1)

    def evaluate(self,part):
        self.n=len(part)
        s=self.s
        x=s.batch([(n,b)for n,b,d in part]).repeat(self.count,1)
        self.branches(x)[1]=s.batch([(n,d)for n,b,d in part])
        self.record=[]
        digit_scores=[]
        with hooks() as add:
            for i in self.positions:
                att=s.layers[i].self_attn
                add(att.v_norm if hasattr(att,'v_norm')else att.v_proj,lambda m,a,y,i=i:self.substitute(y,i))
                add(att.o_proj,lambda m,a,i=i,att=att:self.head(a,i,att),pre=True)
            add(self.mlp.gate,self.save_route)
            for m in (self.mlp.shared_expert,self.mlp.shared_expert_gate):add(m,self.shared)
            add(self.mlp,self.inject)
            for self.steps in range(1,5):
                out=self.branches(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1])
                y=out.argmax(-1)
                digit_scores.append(out[:,:,s.digits].float())
                for j in self.dest:y[j+1]=y[j]
                x=torch.cat([x,y.flatten()[:,None]],1)
        dec=self.branches(x)[:,:,s.e+1:]
        logits=torch.stack(digit_scores,2)
        probs=torch.tensor(self.record).permute(1,2,0)
        keys=['clean','target']+[self.keys[j]for j in self.dest]
        ids={k:dec[self.keys.index(k)].tolist() for k in keys}
        scores={k:logits[self.keys.index(k)].tolist() for k in keys}
        weights={self.keys[j]:probs[i].tolist()for i,j in enumerate(self.dest)}
        for group in self.plan:
            for info in (ids,scores):assert info[group+'_sham']==info['clean']
        return dict(ids=ids,logits=scores,weight=weights)

@torch.inference_mode()
def main(bs,mode='test'):
    s=Model('q4')
    assert mode in ('test','pilot')
    ps=sample('test')
    if mode=='pilot':ps=ps[:bs]
    plan=setups()
    driver=FreeExpert(s,plan)
    print('branches',len(driver.keys),flush=True)
    hdr=dict(arms=arms(),plan=plan,meta=s.meta(),cases=ps,bs=bs)
    stage=Resume('q4_individual_'+mode,hdr,['individual','individual_plan','groups_plan','consensus','scoring'])
    parts=[]
    for i in range(0,len(ps),bs):
        v=stage(i,lambda:driver.evaluate(ps[i:i+bs]))
        parts.append(v)
        print(mode,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if mode=='test':archive('q4_individual',dict(hdr,parts=parts))
    else:print({k:val[0]for k,val in parts[0]['ids'].items()})
if __name__=='__main__':main(int(sys.argv[1]),*sys.argv[2:])
