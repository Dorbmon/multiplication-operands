"""Separate block zero writes, including the path from attention through M0."""
import time,sys
import torch
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from initial import Early
from panel import sample

class Entry(Early):
    def __init__(self,s):
        super().__init__(s)
        self.names=self.names+['clamp','via','joint']
        self.labels=self.names+['through_ref','stop_ref']
        self.idx={k:i for i,k in enumerate(self.labels)}
        self.early=['A0','stop','stop_pair','stop_ref','clamp','joint']
        self.which.update(through='A0',through_pair='A0')
    def first(self,h,kind):
        z=self.group(h.clone())
        r=self.s.r
        k=self.idx
        if kind=='A0':
            for v in self.early:z[k[v],:,r]=z[1,:,r]
            z[k['fixed'],:,r]=z[2,:,r]
            z[k['restore'],:,r]=z[0,:,r]
            z[k['sham'],:,r]=z[0,:,r]
        elif kind=='M0':
            z[k['clamp'],:,r]=z[0,:,r]
            z[k['via'],:,r]=z[k['A0'],:,r]
            z[k['joint'],:,r]=z[1,:,r]
            z[k['M0'],:,r]=z[1,:,r]
        else:
            assert kind=='block'
            z[k[kind],:,r]=z[1,:,r]
        return z.flatten(0,1)
    def at_output(self,h):
        z=self.group(h.clone())
        k=self.idx
        s=self.s
        for label in self.which:
            ref='A0' if label.startswith('stop')else'clean'
            z[k[label],:,s.r]=z[k[ref],:,s.r]
        y=z.unflatten(-1,(-1,s.layers[self.i].self_attn.head_dim))
        for name in ['stop','through']:
            y[k[name+'_pair'],:,s.e:,self.rest]=y[k[name+'_ref'],:,s.e:,self.rest]
        return (z.flatten(0,1),)

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    exp=Entry(s)
    rows=sample('test')
    o=dict(meta=s.meta(),bs=bs,site=exp.i,pair=exp.pair,pairs=rows,ids={})
    stage=Resume(key+'_entrance',o,['initial','entrance','scoring'])
    for j in range(0,len(rows),bs):
        y=stage(j,lambda:exp.generate(rows[j:j+bs]))
        for k,v in y.items():o['ids'].setdefault(k,[]).extend(v)
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_entrance',o)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
