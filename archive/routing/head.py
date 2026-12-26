"""Isolate the single R-to-E read separating adjacent operator interventions."""
import sys,json,gzip
import torch
from query import ROOT,Model
from operator_trace import Trace,run
from plan import PREFIX,pivot,headrows

class Head(Trace):
    def __init__(self,s,width,where):
        super().__init__(s,width+1)
        self.width=width
        self.i=where
    def setup(self,arms):
        self.names=['base','target']+list(arms)
        self.ref=self.count-1
        self.goal=self.names.index('all')if 'all'in arms else None
        self.shift=[self.names.index(k)for k,v in arms.items()if v[0] in ['both','keys','values']]+[self.ref]
        def idx(labels):return [self.names.index(k)for k,v in arms.items()if v[0] in labels]
        self.key=idx(['keys','both'])
        self.value=idx(['values','both'])
        self.rows=[(self.names.index(k),[h for h in range(14)if h not in v[1]])for k,v in arms.items()if v[0] in ['both','keys','values']and len(v[1])<14]
    def install(self,add):
        def adjust(x,i):
            z=self.group(x.clone())
            if self.goal is not None:z[self.goal]=z[1]
            if i>self.i:z[self.shift,:,1]=z[1,:,1]
            return z.flatten(0,1)
        for i in range(17):add(self.s.layers[i],lambda m,x,i=i:(adjust(x[0],i),*x[1:]),pre=True)
        def change(h,indices):
            z=self.group(h.clone())
            if indices:z[indices,:,1]=z[1,:,1]
            return z.flatten(0,1)
        a=self.s.layers[self.i].self_attn
        add(a.k_proj,lambda m,x,h:change(h,self.key))
        add(a.v_proj,lambda m,x,h:change(h,self.value))
        def restrict(m,x):
            z=self.group(x[0].clone())
            y=z.unflatten(-1,(14,64))
            for k,other in self.rows:y[k,:,2,other]=y[self.ref,:,2,other]
            return (z.flatten(0,1),)
        add(a.o_proj,restrict,pre=True)

def main(bs,width):
    o=json.load(gzip.open(ROOT/'data/relay.json.gz'))
    i=pivot(o)
    s=Model(PREFIX)
    run(s,Head(s,width,i),headrows(),bs,['dev','test'],'head',i)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
