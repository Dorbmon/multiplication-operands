"""At the decision after the first two digits, change a single cached source."""
import sys,time,hashlib,json
import numpy as np
import torch
from length_plan import (ROOT,DATA,FIXED,PROMPTS,TAGS,SITES,OFFSET,examples,specs,arm,load,
                          choose,pick_heads,encode)
sys.path[:0]=[str(ROOT.parent/'circuit'),str(ROOT.parent)]
from engine import Model,Batch,metadata,archive
from circuit_test import codebook
from recent.batches import Resume

def score(logits):
    return dict(pred=logits.argmax(1).tolist(),logits=logits[:,list(range(15,25))+[198]].float().tolist())

class Query:
    def __init__(self,s,ps,history,code=None):
        self.s=s
        self.batch=b=Batch(s,ps)
        self.code=code
        self.n=len(ps)
        self.last=history[:,1:2]
        self.stop=b.r+3
        b.run(self.config,steps=2,teacher=history)
        assert b.past.get_seq_length()==self.stop
        b.i=2
        self.refs={}
        self.baseline=self.decide(save=True)
    def config(self,b,add):
        if self.code is not None:b.value_edge(add,self.code)
    def decide(self,source=None,changes=(),mode='kv',heads=None,save=False):
        b=self.batch
        b.past.crop(self.stop)
        def observe(t,add):
            self.config(t,add)
            if save:
                for i,l in enumerate(t.layers):
                    def store(m,a,i=i):self.refs[i]=a[0].clone()
                    add(l.self_attn.o_proj,store,pre=True)
            if heads is not None:
                assert len(changes)==1
                i,p=changes[0]
                def keep(m,a):
                    q=a[0].view(self.n,14,64)
                    z=self.refs[i].clone().view(self.n,14,64)
                    z[:,list(heads)]=q[:,list(heads)]
                    return (z.reshape_as(a[0]),)
                add(t.layers[i].self_attn.o_proj,keep,pre=True)
        stored=[]
        # Current token and output projection are recomputed by the model.
        # Entries older than it are restored after the query. DynamicCache
        # may replace rather than mutate a tensor when appending a token.
        for j,p in changes:
            t=b.r+OFFSET[p]
            for which,name in [('k','keys'),('v','values')]:
                if which not in mode:continue
                orig=getattr(b.past.layers[j],name)
                src=getattr(source.batch.past.layers[j],name)
                stored.append((j,t,name,orig[:,:,t].clone()))
                orig[:,:,t]=src[:,:,t]
        try:
            answer=score(b.step(self.last,observe))
        finally:
            for j,t,name,old in stored:getattr(b.past.layers[j],name)[:,:,t]=old
        return answer

def groups(task):return ('base','pair')if task=='right'else ('base',)
def build(s,book,ps,task,step,selected=None):
    desired=encode(np.asarray([m*d for n,b,m,d in ps]))[:,:2]
    history=torch.as_tensor(desired,device='cuda')
    original=[(n,b)for n,b,m,d in ps]
    target=[(m,d)for n,b,m,d in ps]
    code=book[[d-1 for n,b,m,d in ps]]
    ids=lambda facts:Batch(s,facts).run(steps=4).tolist()
    out=dict(base=ids(original),alt=ids(target),predictions={})
    c=out['predictions']
    source=Query(s,target,history)
    c['target']=source.baseline
    for group in groups(task):
        q=Query(s,original,history,code if group=='pair'else None)
        c[group]=q.baseline
        if step=='scan':
            for j,p in specs(task):
                c[arm(group,j,p)]=q.decide(source,[(j,p)])
            c[group+'_all']=q.decide(source,specs(task))
            c[group+'_identity']=q.decide(q,specs(task))
            assert c[group+'_identity']==c[group]
            if group=='base':assert c[group+'_all']==c['target']
        else:
            j,p=selected[group]['site']
            site=[(j,p)]
            c[group+'_all_heads']=q.decide(source,site)
            for mode in ('k','v'):c[group+'_'+mode]=q.decide(source,site,mode)
            for h in range(14):c[f'{group}_head_{h}']=q.decide(source,site,heads=[h])
            if step=='test':
                heads=selected[group]['heads']
                c[group+'_chosen']=q.decide(source,site,heads=heads)
                c[group+'_rest']=q.decide(source,site,heads=[h for h in range(14)if h not in heads])
                for pos in SITES[task]:c[arm(group,j,pos)]=q.decide(source,[(j,pos)])
                c[group+'_all']=q.decide(source,specs(task))
                c[group+'_identity']=q.decide(q,specs(task))
                assert c[group+'_identity']==c[group]
                if group=='base':assert c[group+'_all']==c['target']
                if task=='matched':
                    for i,donor in enumerate(FIXED):
                        other=Query(s,[donor]*len(ps),history)
                        c[group+'_fixed'+str(i)]=q.decide(other,site)
    return out

def compile(parts):
    base=dict(base=[],alt=[],predictions={})
    for p in parts:
        for name in ('base','alt'):base[name]+=p[name]
        for k,o in p['predictions'].items():
            q=base['predictions'].setdefault(k,dict(pred=[],logits=[]))
            for field in q:q[field]+=o[field]
    return base

def checksum():
    x=hashlib.sha256()
    for name in ('stopping/run','stopping/length_plan','sparse/sparsity','circuit/engine','circuit/circuit_test',
                 'circuit/grid'):
        x.update((ROOT.parent/(name+'.py')).read_bytes())
    return x.hexdigest()

@torch.inference_mode()
def main(bs=180):
    s=Model()
    book=codebook(s)
    sha=checksum()
    for tag,prefix in zip(TAGS,PROMPTS):
        if tag=='alternate':
            del s
            s=Model(prefix)
        for task in ('matched','right'):
            selected=None
            for phase in (('scan','heads','test')if tag=='original'else ('test',)):
                key='_'.join((tag,task,phase))
                split='test'if phase=='test' else 'dev'
                pairs=examples(task,split)
                if phase=='test':selected=load('original_'+task+'_heads')['chosen']
                config=dict(tag=tag,task=task,phase=phase,bs=bs,meta=metadata(),rows=pairs,prefix=s.prefix,selection=selected)
                cache=Resume('stop_'+key,dict(config,sha=sha),[])
                parts=[]
                for i in range(0,len(pairs),bs):
                    values=cache(i,lambda:build(s,book,pairs[i:i+bs],task,phase,selected))
                    parts.append(values)
                    print(key,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                result=dict(config,**compile(parts))
                if phase=='scan':
                    selected={g:dict(site=choose(result,task,g))for g in groups(task)}
                elif phase=='heads':
                    selected={g:dict(site=selected[g]['site'],heads=pick_heads(result,g))for g in groups(task)}
                result['chosen']=selected
                print(key,selected,flush=True)
                archive(DATA/(key+'.json.gz'),result)
if __name__=='__main__':main()
