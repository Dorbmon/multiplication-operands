"""Do later digits depend on the right operand, the equals sign, or both?"""
import sys,time
import torch
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from interchange import hooks
from panel import continuations
from scoring import load,Scores
from cache_plan import generation,Outcomes

class Free:
    def __init__(self,s,plans):
        self.s=s
        self.plans=plans
        self.names=['clean','target']+list(plans)
        self.keys=self.names+['ref_'+k for k,p in plans.items() if 'heads' in p]
        self.index={k:i for i,k in enumerate(self.keys)}
        self.refs={self.index['ref_'+k]:self.index[k] for k,p in plans.items() if 'heads' in p}
        self.edits={}
        for i in range(len(s.layers)):
            ops={k:[] for k in ['R','E','v','ev','heads']}
            for arm,plan in plans.items():
                a=self.index[arm]
                for k in ['R','E']:
                    if i in plan.get(k,[]):ops[k].append(a)
                for k in ['v','ev']:
                    if i==plan.get(k):ops[k].append(a)
                if str(i) in plan.get('heads',{}):
                    ops['heads'].append((a,self.index['ref_'+arm],plan['heads'][str(i)]))
            self.edits[i]=ops

    def group(self,x):return x.unflatten(0,(len(self.keys),self.n))

    def pre(self,i,args):
        ops=self.edits[i]
        if not (ops['R'] or ops['E']):return
        x=self.group(args[0].clone())
        for pos,k in [(self.s.r,'R'),(self.s.e,'E')]:
            for a in ops[k]:x[a,:,pos]=x[1,:,pos]
        return (x.flatten(0,1),*args[1:])

    def value(self,i,h):
        ops=self.edits[i]
        v=self.group(h.clone())
        for pos,k in [(self.s.r,'v'),(self.s.e,'ev')]:
            for a in ops[k]:v[a,:,pos]=v[1,:,pos]
        return v.flatten(0,1)

    def restrict(self,i,m,args):
        att=self.s.layers[i].self_attn
        z=self.group(args[0].clone())
        y=z.unflatten(-1,(-1,att.head_dim))
        for arm,ref,keep in self.edits[i]['heads']:
            other=[h for h in range(y.shape[-2]) if h not in keep]
            y[arm,:,:,other]=y[ref,:,:,other]
        return (z.flatten(0,1),)

    def post(self,i,h):
        z=self.group(h.clone())
        z[2:,:,:self.s.e+1]=z[0:1,:,:self.s.e+1]
        # A mate receives the very same block input, including any
        # interventions at earlier layers. It differs only at this layer.
        for ref,arm in self.refs.items():z[ref]=z[arm]
        return z.flatten(0,1)

    def run(self,pairs):
        self.n=len(pairs)
        s=self.s
        x=s.batch([(n,b) for n,b,d in pairs]).repeat(len(self.keys),1)
        self.group(x)[1]=s.batch([(n,d) for n,b,d in pairs])
        with hooks() as add:
            for i,l in enumerate(s.layers):
                add(l,lambda m,a,i=i:self.pre(i,a),pre=True)
                add(l,lambda m,a,h,i=i:self.post(i,h))
                if self.edits[i]['v'] or self.edits[i]['ev']:
                    att=l.self_attn
                    add(att.v_norm if hasattr(att,'v_norm') else att.v_proj,lambda m,a,h,i=i:self.value(i,h))
                    add(att.o_proj,lambda m,a,i=i:self.restrict(i,m,a),pre=True)
            for _ in range(4):
                y=self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for ref,arm in self.refs.items():y[ref]=y[arm]
                x=torch.cat([x,y.flatten()[:,None]],1)
        values=self.group(x)[:,:,s.e+1:]
        assert torch.equal(values[2:,:,0],values[0:1,:,0].expand_as(values[2:,:,0]))
        assert torch.equal(values[0],values[self.index['identity']])
        return {k:values[j].tolist() for j,k in enumerate(self.names)}

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    site=Scores(load(key+'_dev')).select()['edge']
    d,h=[Outcomes(load(key+'_cache_'+p)) for p in ('dev','heads')]
    plans=generation(d,h,site)
    engine=Free(s,plans)
    pairs=continuations('test')
    out=dict(meta=s.meta(),read=site,pairs=pairs,plans=plans,bs=bs,ids={})
    stage=Resume(key+'_cache_free',out,['cache_free','cache_plan','scoring'])
    for j in range(0,len(pairs),bs):
        ids=stage(j,lambda:engine.run(pairs[j:j+bs]))
        for k,y in ids.items():out['ids'].setdefault(k,[]).extend(y)
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_cache_free',out)
    print(Outcomes(out).summary()['count'])

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
