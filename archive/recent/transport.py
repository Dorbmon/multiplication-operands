"""Where does the exchanged mixed term become a digit-directed write?"""
import torch
import sys,time
from exchange_terms import Exchange
from runtime import Model,archive
from scoring import load
from interchange import hooks
from matched import panel

SETTINGS={'q25':(20,21,64),'q35s':(17,19,48)}

class Path(Exchange):
    def intercept(self,x):
        s=self.s
        l=s.layers[self.stop]
        q={}
        def store(name,h):q[name]=h[:,-1].clone()
        with hooks() as add:
            add(l.post_attention_layernorm,lambda m,a,h:store('resid',a[0]))
            add(l.mlp,lambda m,a,h:store('write',h))
            for j in range(self.i+1,self.stop+1):
                x=s.layers[j](x,**self.kw[j])
        assert torch.equal(x[:,-1],q['resid']+q['write'])
        return x,q['resid'],q['write']
    def intervene(self,indices):
        a,b,_=indices.unbind(1)
        target=a[:,3]
        bank=self.bank
        ca,_=self.term(a)
        cb,_=self.term(b)
        delta=cb-ca
        H=bank['hidden'][target]
        altered=H.clone()
        altered[:,-1]=bank['x'][target]+(bank['y'][target].float()+delta).to(H.dtype)
        diff=altered[:,-1].float()-H[:,-1].float()
        x0,r0,o0=self.intercept(H)
        x1,r1,o1=self.intercept(altered)
        l=self.s.layers[self.stop]
        def mlp(h):return l.mlp(l.post_attention_layernorm(h))
        def shift(x,t):return (x.float()+t).to(x.dtype)
        def project(x):return (x@self.basis)@self.basis.T
        # Match GEMM layout with the native computation. The MLP acts
        # independently on each position.
        def evaluate(y):
            x=r0[:,None].expand(-1,H.shape[1],-1).contiguous()
            x[:,-1]=y
            return mlp(x)[:,-1]
        assert torch.equal(o0,evaluate(r0))
        assert torch.equal(o1,evaluate(r1))
        plus=evaluate(shift(r0,diff))
        minus=evaluate(shift(r1,-diff))
        movement=o1.float()-o0.float()
        direct=project(movement)
        residual=movement-direct
        results=dict(same=r0+o0,change=r1+o1,hold=r1+o0,only=r0+o1,
            direct=r0+plus,indirect=r0+minus,remove=r1+minus,
            digit=r0+shift(o0,direct),other=r0+shift(o0,residual),
            drop_digit=r1+shift(o1,-direct),
            hidden_input=r0+evaluate(shift(r0,diff-project(diff))),
            digit_input=r0+evaluate(shift(r0,project(diff))))
        assert torch.equal(x0[:,:-1],x1[:,:-1])
        out={}
        for label,value in results.items():
            y=x0.clone()
            y[:,-1]=value
            for j in range(self.stop+1,len(self.s.layers)):
                y=self.s.layers[j](y,**self.kw[j])
            z=self.s.m.lm_head(self.norm(y)[:,-1].contiguous())
            out[label]=z.argmax(1),z[:,self.s.digits].float()
        return out

    def run_path(self,stop):
        self.stop=stop
        indices=self.data[:,[[0,1,2],[1,0,3]]].flatten(0,1)
        ids={}
        scores={}
        for j in range(0,len(indices),self.bs):
            ix=indices[j:j+self.bs]
            part=torch.cat([ix,ix[:1].expand(self.bs-len(ix),-1,-1)])
            for k,(tokens,logits) in self.intervene(part).items():
                ids.setdefault(k,[]).extend(tokens[:len(ix)].tolist())
                scores.setdefault(k,[]).extend(logits[:len(ix)].tolist())
            print(self.s.key,self.i,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        ref=load(self.s.key+'_swap_'+str(self.i))
        for k in ['same','change']:assert ids[k]==ref['ids'][k]
        return dict(ids=ids,digit_logits=scores,facts=self.vocab,natural=self.bank['tokens'].tolist())

@torch.inference_mode()
def main(key):
    torch.set_float32_matmul_precision('highest')
    s=Model(key)
    i,j,bs=SETTINGS[key]
    rows=panel()
    model=Path(s,i,bs,rows)
    out=model.run_path(j)
    archive(key+'_transfer',dict(meta=s.meta(),cases=rows,source=i,receiver=j,bs=bs,**out))
if __name__=='__main__':main(sys.argv[1])
