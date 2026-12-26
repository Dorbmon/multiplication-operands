"""Select supporting reads of the left input independently of the right site."""
import sys
import time
from contextlib import contextmanager
import torch
from short_sequence import followup_model
from runtime import archive
from panel import rectangles,dev_rectangles
from scoring import load,Scores
from interchange import Sweep,hooks
from route_plan import plan,select
from plans import Edit

class Left(Sweep):
    def __init__(self,model,plans,site):
        super().__init__(model,plans,cap=500)
        self.site=site
        self.offsets={'L':slice(self.r-3,self.r-1),'T':self.r-3,'U':self.r-2,'star':self.r-1,'right':self.r}

    def modify_v(self,v):
        if self.current is None:
            self.saved['left']=self.regroup(v).clone()
            return v
        if not any(self.ops[mode] for mode in self.offsets):return v
        z=self.regroup(v.clone())
        for mode,pos in self.offsets.items():
            for j,e in self.ops[mode]:z[j,:,pos]=self.saved['left'][e.src,:,pos]
        return z.flatten(0,1)

    def key(self,m,a,h):
        if self.current is None:
            self.saved['k']=self.regroup(h).clone()
            return h
        if not self.ops['key']:return h
        z=self.regroup(h.clone())
        for j,e in self.ops['key']:
            pos=self.offsets['L']
            z[j,:,pos]=self.saved['k'][e.src,:,pos]
        return z.flatten(0,1)

    @contextmanager
    def patched(self):
        att=self.s.layers[self.site].self_attn
        with hooks() as add,super().patched():
            add(att.k_norm if hasattr(att,'k_norm') else att.k_proj,self.key)
            yield

    def layer_end(self,i,m,args,kw,h):
        super().layer_end(i,m,args,kw,h)
        # A left input read is restricted to queries at or after E.
        # MLP updates are positionwise. Erase changes to T,U,*,R before
        # another block sees them. No reference is drawn from the goal row.
        clean=self.regroup(h)[0]
        for name in self.by_layer[i]:
            self.state[name][:,:self.e]=clean[:,:self.e]

    def run_rectangles(self,facts,left=False):
        groups=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in facts]))
        def normal(facts):return self.s.batch(facts,[n*b for n,b in facts])
        prefix=self.s.batch(groups[0],[m*b for m,b in groups[1 if left else 3]])
        self.n=len(facts)
        self.active=[]
        self.state={}
        self.inputs=torch.cat([prefix]+[normal(t) for t in groups])
        with self.patched():native=self.s.m.model(self.inputs,use_cache=False).last_hidden_state
        out={k:self.score(v[:,self.e:])[0] for k,v in zip(['reference','B','X','Y','J'],self.regroup(native))}
        if self.s.key=='q4':
            names=list(self.plans)
            for j in range(0,len(names),5):
                subset=names[j:j+5]
                x=torch.cat([self.state[k] for k in subset+[subset[0]]*(5-len(subset))])
                norm=self.regroup(self.s.m.model.hyper_connection_mixer(x))
                for i,k in enumerate(subset):out[k]=self.score(norm[i,:,self.e:])[0]
        else:
            for name,h in self.state.items():out[name]=self.score(self.s.m.model.norm(h[:,self.e:]))[0]
        self.state={}
        assert out['identity']==out['reference']
        return out

@torch.inference_mode()
def run(key,bs):
    s=followup_model(key)
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    for phase in ['dev','joint','left']:
        j=None if phase=='dev' else select(load(key+'_route_dev'))
        plans=plan(dev.kinds,i,j,left=phase=='left')
        tracker=Left(s,plans,i)
        cases=dev_rectangles() if phase=='dev' else rectangles()
        step=min(bs,32) if phase=='dev' else bs
        out=dict(meta=s.meta(),bs=step,cases=cases,site=i,additional=j,phase=phase,
            plans={k:[vars(e) for e in v] for k,v in plans.items()},ids={})
        for off in range(0,len(cases),step):
            x=tracker.run_rectangles(cases[off:off+step],left=phase=='left')
            for k,v in x.items():out['ids'].setdefault(k,[]).extend(v)
            print(key,phase,j,off,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(key+'_route_'+phase,out)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
