"""Identify which change in a dot product redirects attention to R."""
import torch,sys,time
from pathlib import Path
from plan import OPS,PAIRS,PREFIX,grid
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,archive,metadata,hooks
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

def tokens(s,rows):
    def row(n,b,op):
        ids=s.t.encode(PREFIX+f'{n}{op}{b}=',add_special_tokens=False)
        assert ids[-5:]==[15+n//10,15+n%10,s.t.encode(op,add_special_tokens=False)[0],15+b,28]
        return ids
    x=torch.tensor([[row(n,b,op)for n,b in rows]for op in OPS],device='cuda')
    assert torch.equal(x[:,:,:-3],x[:1,:,:-3].expand_as(x[:,:,:-3]))
    assert torch.equal(x[:,:,-2:],x[:1,:,-2:].expand_as(x[:,:,-2:]))
    return x
class Done(Exception):pass
class Probe:
    def __init__(self,s):
        self.s=s
        self.l=s.layers[16]
        self.a=self.l.self_attn
    def run(self,ids):
        self.e=ids.size(-1)-1
        p=torch.arange(self.e+1,device='cuda')[None]
        self.rope=self.s.m.model.rotary_emb(self.a.q_proj.weight,p)
        out=[]
        def measure(m,a):
            out.append(self.qk(a[0]))
            raise Done
        with hooks()as add:
            add(self.l,measure,pre=True)
            try:self.s.m.model(ids.flatten(0,1),use_cache=False)
            except Done:pass
        q,k=out[0]
        q=q.unflatten(0,(3,-1))
        k=k.unflatten(0,(3,-1))
        assert torch.equal(k[:,:,:,:-3],k[:1,:,:,:-3].expand_as(k[:,:,:,:-3]))
        return q,k
    def qk(self,x):
        a=self.a
        y=self.l.input_layernorm(x)
        def projection(f):return f(y).unflatten(-1,(-1,64)).transpose(1,2)
        q,k=apply_rotary_pos_emb(projection(a.q_proj),projection(a.k_proj),*self.rope)
        return q[:,7:9,-1:].float(),k[:,1:2].float()
    def contrasts(self,x):
        q,k=self.run(x)
        output=[]
        # Keep four groups of logits. Earlier unchanged inputs enter via
        # logsumexp. Last three columns are for O, R and E separately.
        for a,b in PAIRS:
            y=[]
            for u,v in [(a,a),(a,b),(b,a),(b,b)]:
                z=(q[u]@k[v].transpose(-1,-2)).squeeze(-2)*self.a.scaling
                y.append(torch.cat([z[:,:,:-3].logsumexp(-1,keepdim=True),z[:,:,-3:]],-1))
            z=torch.stack(y,2)
            assert torch.equal(z[:,:,::2,0],z[:,:,1::2,0])
            output.append(z)
        return torch.stack(output,1).tolist()

@torch.inference_mode()
def main(bs):
    s=Model(PREFIX)
    p=Probe(s)
    o=dict(meta=metadata(),prefix=PREFIX,pairs=PAIRS,bs=bs)
    for tag in ['dev','test']:
        cases=grid(tag)
        logits=[]
        for j in range(0,len(cases),bs):
            x=tokens(s,cases[j:j+bs])
            logits.extend(p.contrasts(x))
            print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        o[tag]=dict(cases=cases,logits=logits)
    archive(ROOT/'data'/'query.json.gz',o)
if __name__=='__main__':main(int(sys.argv[1]))
