"""Exchange a subset of weighted expert responses at E on the original route."""
import sys,time
from contextlib import contextmanager
import torch
from transformers.integrations import moe
from runtime import Model,archive
from interchange import Sweep,hooks
from groups_plan import RECEIVER
from plans import Edit
from batches import Resume
from cross import tuples
from consensus_plan import CORE,ALTERNATIVES,BITS,labels,random_order

@contextmanager
def capture_terms():
    old=moe._weighted_sum
    records=[]
    def record(x,w,*a,**kw):
        records.append(x)
        return old(x,w,*a,**kw)
    moe._weighted_sum=record
    try:yield records
    finally:moe._weighted_sum=old

class Effects(Sweep):
    def __init__(self,s,bs):
        assert s.m.config._experts_implementation=='grouped_mm'
        super().__init__(s,{k:[Edit(RECEIVER,'manual')]for k in labels()},4*bs)
        self.layer32=s.layers[RECEIVER].mlp
        self.max_err=0

    def remember(self,m,args,result):
        if self.current is None:
            self.routing=tuple(z.reshape(4,self.n,-1,z.shape[-1])[:,:,self.e].clone()for z in result)
    def shared(self,m,args,result):
        if self.current is None:
            out=result.view(4,self.n,-1,result.size(-1))[0,:,self.e].clone()
            if m is self.layer32.shared_expert:self.shared_y=out
            else:self.shared_gate=out

    def make(self,m,x,y):
        # All states have the same batch layout and are measured before any intervention.
        rows=self.regroup(x)[:,:,self.e]
        inp=rows[[0,2,3]].flatten(0,1)
        logits,weight,indices=self.routing
        idx=indices[0]
        w=weight[0]
        present=torch.stack([idx==j for j in CORE],2)
        groups=torch.cat([present,~present.any(-1,keepdim=True)],-1)
        assert torch.all(groups.sum(2)==1)
        self.record={'routes':indices.transpose(0,1).tolist(),'weight':w.tolist(),'alternatives':{},'effects':{}}
        self.record['router']=logits[0].float().tolist()
        shared=torch.sigmoid(self.shared_gate)*self.shared_y
        def expert(ids):
            with capture_terms() as captures:
                z=m.experts(inp,ids.repeat(3,1),w.repeat(3,1))
            assert len(captures)==1
            raw=self.regroup(captures[0])
            assert torch.equal(moe._weighted_sum(raw[0],w),z[:self.n])
            return self.regroup(z),raw
        total,terms=expert(idx)
        assert torch.equal(total[0]+shared,self.regroup(y)[0,:,self.e])
        self.out={'identity':total[0]+shared}
        norm=lambda x:x.norm(dim=1,keepdim=True)
        ref=total[0].float()
        def metric(d,suffix,candidate,main,scaled):
            diff=candidate.float()-ref
            a,b=norm(diff),norm(main)
            assert b.min()>0
            cosine=(diff*main).sum(1,keepdim=True)/(a*b).clamp_min(1e-12)
            values=torch.cat([a,b,cosine],1)
            self.record['effects'][d+suffix]=values.tolist()
            self.out[scaled]=(ref+diff*b/a.clamp_min(1e-12)).to(shared.dtype)+shared
        for j,d in enumerate('AB',1):
            main=total[j].float()-ref
            for mask in BITS:
                on=torch.tensor([bool(mask&(1<<r)) for r in range(4)],device='cuda')
                keep=(groups&on).any(2)
                parts=torch.where(keep[...,None],terms[j],terms[0])
                value=moe._weighted_sum(parts,w).to(shared.dtype)
                if mask in (0,15):assert torch.equal(value,total[0 if mask==0 else j])
                self.out[d+str(mask)]=value+shared
                metric(d,str(mask),value,main,d+'norm'+str(mask))
        # Use the same alternate route for both donors. The positions in the
        # recipient route are ordered by gate weight, which remains unchanged.
        excluded=torch.zeros_like(logits[0],dtype=torch.bool)
        for j in (0,2,3):excluded.scatter_(1,indices[j],True)
        order=torch.as_tensor(random_order(range(self.start,self.start+self.n)),device='cuda')
        available=~excluded.expand(5,-1,-1).gather(2,order)
        random_ids=order.gather(2,torch.topk(torch.where(available,torch.arange(256,device='cuda'),256),8,largest=False).indices)
        best=logits[0].float().masked_fill(excluded,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:8]
        extras=torch.cat([best[None],random_ids])
        for key,ids in zip(ALTERNATIVES,extras):
            assert not excluded.gather(1,ids).any()
            alt,_=expert(ids)
            self.record['alternatives'][key]=ids.tolist()
            self.out['base_'+key]=alt[0]+shared
            for j,d in enumerate('AB',1):
                self.out[d+'raw_'+key]=alt[j]+shared
                delta=alt[j].float()-alt[0].float()
                self.out[d+'add_'+key]=(ref+delta).to(shared.dtype)+shared
                metric(d,'_'+key,ref+delta,total[j].float()-ref,d+'adj_'+key)
        assert set(self.out)==set(self.plans)

    def mlp_hook(self,m,args,h):
        if m is not self.layer32:return
        if self.current is None:self.make(m,args[0],h)
        else:
            x=self.regroup(h)
            for j,name in enumerate(self.current):x[j,:,self.e]=self.out[name]
            return h

    def evaluate(self,rows,start):
        self.start=start
        n=self.n=len(rows)
        self.active=[]
        self.state={}
        s=self.s
        facts=[[(n,b)for n,b,d,a,z in rows],[(n,d)for n,b,d,a,z in rows],
               [(a,d)for n,b,d,a,z in rows],[(z,b)for n,b,d,a,z in rows]]
        self.inputs=torch.cat([s.batch(g)for g in facts])
        assert self.inputs.shape==(4*n,s.e+1)
        with self.patched(),hooks() as add:
            add(self.layer32.gate,self.remember)
            for m in (self.layer32.shared_expert,self.layer32.shared_expert_gate):add(m,self.shared)
            native=s.m.model(self.inputs,use_cache=False).last_hidden_state
        names=['clean','target','A','B']
        hidden={k:z[:,s.e:] for k,z in zip(names,self.regroup(native))}
        keys=list(self.plans)
        for i in range(0,len(keys),4):
            names=keys[i:i+4]
            full=names+[names[0]]*(4-len(names))
            x=torch.cat([self.state[k] for k in full])
            y=self.regroup(s.m.model.hyper_connection_mixer(x))
            for k,z in zip(names,y):hidden[k]=z[:,s.e:].clone()
        # Use one layout for the LM head across donors, sham, and real arms.
        out={k:self.score(v)for k,v in hidden.items()}
        for k in ['identity','A0','B0','Anorm0','Bnorm0']:assert out[k]==out['clean']
        self.state={}
        self.out={}
        return dict(scores=out,**self.record)

@torch.inference_mode()
def main(bs,mode='opposed'):
    pilot=mode=='pilot'
    assert pilot or mode=='opposed'
    s=Model('q4')
    rows=tuples()
    if pilot:rows=rows[:bs]
    plan=Effects(s,bs)
    hdr=dict(cases=rows,meta=s.meta(),bs=bs,core=CORE,site=RECEIVER,arms=labels())
    stage=Resume('q4_consensus_'+mode,hdr,['groups_plan','consensus_plan','consensus','cross','plans'])
    parts=[]
    for j in range(0,len(rows),bs):
        chunk=stage(j,lambda:plan.evaluate(rows[j:j+bs],j))
        parts.append(chunk)
        print(mode,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if not pilot:archive('q4_consensus',dict(**hdr,parts=parts))
    else:
        for k in ['clean','A','B','B7','B8','B15']:print(k,[t[0]for t in parts[0]['scores'][k][0]])
if __name__=='__main__':main(int(sys.argv[1]),*sys.argv[2:])
