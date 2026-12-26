"""Can one constant at the first MLP specify digits across arithmetic operations?"""
import sys,time
from pathlib import Path
import torch
from input import Constant,Model,ROOT,metadata,archive,hooks,channel_sets,TASKS,panel
from engine import DEFAULT

def attention(s,text):
    ids=s.t.encode(text,add_special_tokens=False)
    t=torch.tensor([ids],device='cuda')
    out=[]
    def save(m,a,h):out.append(h[0].clone())
    with hooks()as add:
        add(s.layers[0].self_attn.o_proj,save)
        s.m.model(t,use_cache=False)
    return out[0],ids

def shifts(s):
    att=s.layers[0].self_attn
    assert att.v_proj.bias.shape==(128,)and att.o_proj.bias is None
    # The order is 7 query heads for each of the two value groups.
    bias=att.o_proj(att.v_proj.bias.view(2,64).repeat_interleave(7,0).flatten())
    neutral,ids=attention(s,'Digit: 0')
    assert ids[-1]==15
    shifted=neutral[-1]
    anchors,ids=attention(s,DEFAULT+'24*5=')
    assert ids[-5:]==[17,19,9,20,28]
    a=anchors[[-5,-4,-2]]
    u=a.float().mean(0).bfloat16()
    vectors=dict(zero=torch.zeros_like(u),bias=bias,neutral=shifted,mean=u,tens=a[0],units=a[1],right=a[2],
                no_bias=shifted-bias,reverse=-shifted)
    for j in range(3):
        ids=torch.randperm(u.numel(),generator=torch.Generator().manual_seed(5610+j),device='cpu')
        vectors[f'random{j}']=shifted[ids.cuda()]
    return vectors

class Global(Constant):
    def __init__(self,s,key,E,vectors):
        self.s=s
        self.design=d=panel(key)
        self.steps=d['steps']
        self.e=E
        self.names=['null','local']+list(vectors)
        self.idx={k:j for j,k in enumerate(self.names)}
        start=len(s.t.encode(d['prefix'],add_special_tokens=False))
        self.pos=list(range(start,start+d['w']))+list(range(start+d['w']+1,start+d['w']+1+d['h']))
        self.p=torch.tensor(self.pos,device='cuda')
        self.l=s.layers[0]
        self.sets={}
        self.values=self.l.mlp(self.l.post_attention_layernorm(E[None]+torch.stack(list(vectors.values()))[:,None]))
    def output(self,m,a,h):
        z=self.group(h.clone())
        z[1,:,self.p]=self.ctx
        z[2:,:,self.p]=self.values[:,self.new]
        return z.flatten(0,1)
    def generate(self,anchor,rows):
        self.n=len(rows)
        self.new=self.digits(rows)
        ids=self.tokens([anchor]).repeat(len(self.names)*self.n,1)
        assert torch.equal(ids,ids[:1].expand_as(ids))
        with hooks()as add:
            add(self.l.self_attn.o_proj,self.attention)
            add(self.l.mlp,self.output)
            start=self.s.m(ids,use_cache=True,logits_to_keep=1)
        out=self.group(self.decode(None,start))
        assert torch.equal(out[0],out[0,:1].expand_as(out[0]))
        return {name:out[j].tolist()for j,name in enumerate(self.names)}

@torch.inference_mode()
def main(keys):
    s=Model()
    E=s.m.model.embed_tokens(torch.arange(15,25,device='cuda'))
    vectors=shifts(s)
    print({k:round(v.float().norm().item(),5)for k,v in vectors.items()})
    for key in keys:
        exp=Global(s,key,E,vectors)
        rows=exp.design['rows']
        bs=16
        o=dict(meta=metadata(),task=key,design=exp.design,bs=bs,
               shifts={k:y.float().tolist()for k,y in vectors.items()},ids={})
        for tag,anchor in zip(['small','large'],exp.design['anchors']):
            for j in range(0,len(rows),bs):
                part=rows[j:j+bs]
                y=exp.generate(anchor,part+[part[0]]*(bs-len(part)))
                for k,t in y.items():o['ids'].setdefault(tag+'_'+k,[]).extend(t[:len(part)])
                if j%(bs*8)==0:print(key,tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        archive(ROOT/'data'/('offset_'+key+'.json.gz'),o)
if __name__=='__main__':main(sys.argv[1:]or TASKS)
