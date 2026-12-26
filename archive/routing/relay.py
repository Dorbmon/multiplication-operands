"""Trace the causal effect of the operator at the right digit."""
import sys,json,gzip
from operator_trace import Trace,Model,run,ROOT
from plan import PREFIX,relay,selection

class Relay(Trace):
    def setup(self,arms):
        self.names=['base','target']+list(arms)
        self.active={}
        for label,spec in arms.items():
            self.active.setdefault(spec[0],[]).append((self.names.index(label),*spec[1:]))
    def install(self,add):
        def adjust(x,i):
            z=self.group(x.clone())
            for k,a in self.active.get('ref',[]):z[k]=z[a]
            for k,_ in self.active.get('force',[]):z[k,:,1]=z[1,:,1]
            for m in ('start','persist'):
                for k,j in self.active.get(m,[]):
                    if i==j or (m=='persist'and i>=j):z[k,:,1]=z[1,:,1]
            return z.flatten(0,1)
        for i in range(17):
            a=self.s.layers[i]
            add(a,lambda m,x,i=i:(adjust(x[0],i),*x[1:]),pre=True)
            if i==16:continue
            def intervene(x,items):
                z=self.group(x.clone())
                for k,h in items:
                    if h is None:z[k,:,1]=z[1,:,1]
                    else:
                        t=z.unflatten(-1,(14,64))
                        t[k,:,1,h]=t[1,:,1,h]
                return z.flatten(0,1)
            for name,part in [('state',a),('mlp',a.mlp),('attention',a.self_attn.o_proj)]:
                items=[(k,None)for k,j in self.active.get(name,[])if j==i]
                if name=='attention':
                    items.extend((k,[h])for k,j,h in self.active.get('head',[])if j==i)
                    items.extend((k,[t for t in range(14)if t!=h])for k,j,h in self.active.get('without',[])if j==i)
                    if items:add(part,lambda m,x,t=items:(intervene(x[0],t),),pre=True)
                elif items:add(part,lambda m,x,y,t=items:intervene(y,t))

def main(bs,width):
    o=json.load(gzip.open(ROOT/'data/trace.json.gz'))
    i=selection(o)
    assert i==selection(o,1)
    s=Model(PREFIX)
    run(s,Relay(s,width),relay(i),bs,['dev','test'],'relay',i)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
