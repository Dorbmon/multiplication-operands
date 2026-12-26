"""Localize a sufficient group of reads in Qwen4 and test on free answers."""
import sys
import time
import torch
from batches import Resume
from runtime import Model,archive
from panel import sample
from interchange import perform,hooks
from groups_plan import (Edit, plans, phase_plans, arms, singles, choose, SITE, ALL, Scores, load)

@torch.inference_mode()
def scan(model,bs,width):
    order=singles()
    plan=plans(order)
    names=list(plan)
    stage=Resume('q4_groups_dev',dict(meta=model.meta(),order=order,bs=bs,width=width),['groups','groups_plan','plans','scoring'])
    out=None
    for index in range(0,len(names),width):
        requested={'identity':[Edit(SITE,'v',src=0)],'anchor':[Edit(SITE,'v')]}
        requested.update((k,plan[k])for k in names[index:index+width])
        obj=stage(index,lambda:perform(model,sample('dev'),requested,bs))
        for field in ['ids','digit_logits']:
            assert obj[field]['identity']==obj[field]['reference']
        if out is None:out=obj
        else:
            for field in ('pairs','meta','heads','dims'):assert out[field]==obj[field]
            for field in ('plans','ids','digit_logits'):
                assert all(out[field][k]==v for k,v in obj[field].items() if k in out[field])
                out[field].update(obj[field])
        print('dev',index,len(names),time.ctime(),flush=True)
    out.update(bs=bs,width=width,order=order)
    out['choice']=choose(Scores(out),order)
    print(out['choice'])
    archive('q4_groups_dev',out)

class Free:
    def __init__(self,s,plan):
        self.s=s
        self.plan=plan
        self.names=['clean','target']+list(plan)
        # A mate with an identical layer input is needed only for edited
        # subsets. All head restrictions are at the primary read.
        self.refs=[k for k,a in plan.items() if SITE in a and (a[SITE]!=ALL or 'quer' in k)]
        self.keys=self.names+['ref_'+k for k in self.refs]
        self.ix={k:j for j,k in enumerate(self.keys)}
        self.positions=set(i for p in plan.values() for i in p)
        self.jobs={i:[(self.ix[k],k,p[i]) for k,p in plan.items() if i in p] for i in self.positions}
        self.mates=[(self.ix['ref_'+k],self.ix[k])for k in self.refs]
    def batch(self,x):return x.unflatten(0,(len(self.keys),self.n))

    def value(self,h,i):
        t=self.batch(h.clone())
        for row,_,_ in self.jobs[i]:t[row,:,self.s.r]=t[1,:,self.s.r]
        return t.flatten(0,1)

    def head(self,l,a,i):
        s=self.s
        z=self.batch(a[0].clone()).unflatten(-1,(-1,l.head_dim))
        assert z.size(-2)==len(ALL)
        for row,k,which in self.jobs[i]:
            # R cannot read a changed value. Later queries may.
            z[row,:,s.r]=z[0,:,s.r]
            if i!=SITE or k not in self.refs:continue
            ref=z[self.ix['ref_'+k]]
            other=[h for h in ALL if h not in which]
            z[row,:,s.e:,other]=ref[:,s.e:,other]
            if k=='one_query':z[row,:,s.e+1:]=ref[:,s.e+1:]
            if k=='later_queries':z[row,:,s.e]=ref[:,s.e]
        return (z.flatten(-2).flatten(0,1),)

    def step(self,layer,y):
        # Preserve the exact treated input in mates at the next layer.
        t=self.batch(y.clone())
        for r,p in self.mates:t[r]=t[p]
        return t.flatten(0,1)

    def run(self,pairs):
        self.n=len(pairs)
        s=self.s
        x=s.batch([(u,b) for u,b,d in pairs]).repeat(len(self.keys),1)
        self.batch(x)[1]=s.batch([(u,d) for u,b,d in pairs])
        with hooks() as add:
            for i,layer in enumerate(s.layers):
                if i in self.jobs:
                    l=layer.self_attn
                    add(l.v_norm if hasattr(l,'v_norm') else l.v_proj,lambda m,a,h,i=i:self.value(h,i))
                    add(l.o_proj,lambda m,a,i=i,l=l:self.head(l,a,i),pre=True)
                # The input to 27 must equal that of the change being
                # restricted, even for a second value edit earlier than 27.
                if i==SITE-1:add(layer,lambda m,a,h:self.step(m,h))
            for _ in range(4):
                y=self.batch(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(1))
                for r,p in self.mates:y[r]=y[p]
                x=torch.cat((x,y.flatten()[:,None]),1)
        ids=self.batch(x)[:,:,s.e+1:]
        assert torch.equal(ids[0],ids[self.ix['identity']])
        return {k:ids[j].tolist() for j,k in enumerate(self.names)}

@torch.inference_mode()
def test(model,bs):
    order=singles()
    choice=choose(Scores(load('q4_groups_dev')),order)
    plan=arms(choice,order)
    engine=Free(model,plan)
    cases=sample('test')
    out=dict(meta=model.meta(),plans=phase_plans(plan),choice=choice,pairs=cases,bs=bs,ids={})
    print(len(engine.keys),'variants including reference copies',flush=True)
    stage=Resume("q4_groups_test",out,["groups","groups_plan","scoring"])
    for j in range(0,len(cases),bs):
        for k,ids in stage(j,lambda:engine.run(cases[j:j+bs])).items():out['ids'].setdefault(k,[]).extend(ids)
        print('test',j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive('q4_groups_test',out)

if __name__=='__main__':
    model=Model('q4')
    if sys.argv[1]=='dev':scan(model,int(sys.argv[2]),int(sys.argv[3]))
    else:
        assert sys.argv[1]=='test'
        test(model,int(sys.argv[2]))
