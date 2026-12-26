"""Check the three-input interventions by full greedy decoding from the prompt."""
import sys,time
import torch
import torch.nn.functional as F
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from panel import rectangles
from product_plan import LAYERS
from bilinear import products,match

class Comparator:
    def __init__(self,s,layer,mode):
        self.s=s
        self.layer=layer
        self.mode=mode
        self.ops=['sum','mixed','no_c','matched']
        self.names=['base','X','Y','goal','J']+self.ops
        self.rows=list(self.names)
        for arm in self.ops:
            self.rows.extend([arm+q for q in ('B','L','R')])
        self.ix={k:i for i,k in enumerate(self.rows)}
        self.roles={}
        for label in self.rows[4:]:
            self.roles[label]=label[-1] if label not in self.names else 'J'
        self.ref={label:[self.ix[label+q] for q in ('B','L','R')] for label in self.ops}
        self.w=s.layers[layer].mlp.down_proj.weight.float()
    def group(self,x):return x.unflatten(0,(len(self.rows),self.n))
    def values(self,m,a,h):
        z=self.group(h.clone())
        r=self.s.r
        for label,q in self.roles.items():
            j=self.ix[label]
            if q in 'LJ':z[j,:,r-3:r-1]=z[1,:,r-3:r-1]
            if q in 'RJ':z[j,:,r]=z[2,:,r]
        return z.flatten(0,1)
    def restore(self,m,args):
        z=self.group(args[0].clone())
        z[4:,:,:self.s.e]=z[:1,:,:self.s.e]
        return (z.flatten(0,1),)
    def write(self,m,a,h):
        z=self.group(a[0])[:,:,self.s.e:]
        y=self.group(h.clone())
        v=y[:,:,self.s.e:]
        for op,idx in self.ref.items():
            j=self.ix[op]
            b,l,r=v[idx].float().unbind(0)
            joint=v[j].float()
            p,q=products(m,z[idx])
            c=F.linear(p+q,self.w)
            if op=='sum':desired=l+r-b
            elif op=='mixed':desired=l+r-b+c
            elif op=='no_c':desired=joint-c
            elif op=='matched':desired=b+match(joint-c-b,joint-b)
            else:raise KeyError(op)
            v[j]=desired
        return y.flatten(0,1)
    def run(self,part):
        s=self.s
        self.n=len(part)
        inputs=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]))
        raw=[s.batch(g) for g in inputs]
        ids=raw[0].repeat(len(self.rows),1)
        g=self.group(ids)
        for j,c in enumerate(raw):g[j]=c
        if self.mode=='natural':
            for label,q in self.roles.items():g[self.ix[label]]=raw['BLRJ'.index(q)]
        with hooks() as add:
            if self.mode=='repeat':
                for j in (19,23):
                    att=s.layers[j].self_attn
                    add(att.v_proj,self.values)
                    add(att.o_proj,self.restore,pre=True)
            add(s.layers[self.layer].mlp,self.write)
            for _ in range(4):
                tok=self.group(s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for op,idx in self.ref.items():tok[idx]=tok[self.ix[op]].clone()
                ids=torch.cat([ids,tok.flatten()[:,None]],1)
        z=self.group(ids)[:,:,s.e+1:]
        if self.mode=='natural':assert torch.equal(z[3],z[4])
        return {label:z[j].tolist() for j,label in enumerate(self.names)}

@torch.inference_mode()
def main(key,bs,modes):
    s=followup_model(key)
    torch.set_float32_matmul_precision('highest')
    for mode in modes:
        assert mode=='natural' or (mode=='repeat' and key in ['q35m','q35b'])
        cases=rectangles()
        for layer in LAYERS[key]:
            c=Comparator(s,layer,mode)
            obj=dict(meta=s.meta(),mode=mode,receiver=layer,bs=bs,cases=cases,ids={})
            for j in range(0,len(cases),bs):
                for label,y in c.run(cases[j:j+bs]).items():obj['ids'].setdefault(label,[]).extend(y)
                print(key,mode,layer,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            archive(f'{key}_greedy_{mode}_{layer}',obj)
            del c
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
