"""Generate from independently computed left and right prefix entries."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers.cache_utils import DynamicCache

from engine import Model,hooks,archive,metadata
from partition_plan import HERE,BACKGROUND,PROMPTS,MODES,plans,test


def pairs(cache):
    # Shape is layer, key/value, example, key head, position, coordinate.
    return torch.stack([torch.stack([l.keys,l.values]) for l in cache.layers])


def take(z):
    t=z[:,-1]
    ids=t.argmax(-1)
    best=t.gather(1,ids[:,None]).squeeze(1)
    t.scatter_(1,ids[:,None],-torch.inf)
    return ids,best-t.max(-1).values


def ordinary(s,rows):
    out=s.m(s.encode(rows),use_cache=True,logits_to_keep=1)
    cache=out.past_key_values
    original=pairs(cache)[...,:-1,:].clone()
    ids=[]
    gaps=[]
    for j in range(4):
        if j:
            out=s.m(ids[-1][:,None],past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
        y,g=take(out.logits)
        ids.append(y)
        gaps.append(g)
    return original,torch.stack(ids,1).tolist(),torch.stack(gaps,1).tolist()


class Banks:
    def __init__(self,s,key):
        self.s=s
        self.a,self.b=BACKGROUND[key]
        self.base=s.encode([BACKGROUND[key]])[:,:-1]
        self.fixed=self.bank(self.base)
        self.offset=self.base.shape[1]-4
        self.library={}
        self.checks={}

    def bank(self,ids,changed=()):
        with hooks() as put:
            if changed:
                # Change only M0's argument. The main residual branch still
                # contains the constant digit. The other inputs do not move.
                first=self.s.layers[0]
                def remember(m,a,h):self.attention=h[0]
                def supply(m,a):
                    x=a[0].clone()
                    for j,requested in changed:
                        x[:,j]=self.s.m.model.embed_tokens(requested)+self.attention[:,j]
                    return (x,)
                put(first.self_attn,remember)
                put(first.post_attention_layernorm,supply,pre=True)
            y=self.s.m.model(ids,use_cache=True)
        return pairs(y.past_key_values)

    def prepare(self,mode):
        left=torch.arange(10,100,device='cuda')
        right=torch.arange(1,10,device='cuda')
        if mode=='token':
            x=self.s.encode([(n,self.b) for n in range(10,100)])[:,:-2]
            y=self.s.encode([(self.a,b) for b in range(1,10)])[:,:-1]
            l=self.bank(x)
            r=self.bank(y)
        else:
            i=self.offset
            l=self.bank(self.base[:,:-1].repeat(len(left),1),[(i,15+left//10),(i+1,15+left%10)])
            r=self.bank(self.base.repeat(len(right),1),[(i+3,15+right)])
        self.library[mode]=(l[...,self.offset:,:].clone(),r[...,-1:,:].clone())
        assert l.size(-2)==self.offset+3 and r.size(-2)==self.offset+4
        self.checks[mode]=[float((l[:,:,self.a-10:self.a-9]-self.fixed[...,:-1,:]).abs().max()),
                           float((r[:,:,self.b-1:self.b]-self.fixed).abs().max())]
        assert max(self.checks[mode])<.002

    def batch(self,rows,mode,reference):
        left,right=self.library[mode]
        n,b=torch.tensor(rows,device='cuda').T
        self.n=len(rows)
        self.changed=torch.cat([left.index_select(2,n-10),right.index_select(2,b-1)],-2)
        # The joint R is used in named comparison conditions only.
        self.reference=reference[...,-1:,:] if mode=='token' else None

    def initial(self,choices):
        k=len(choices)
        raw=self.fixed.expand(-1,-1,k*self.n,-1,-1,-1).contiguous()
        z=raw.unflatten(2,(k,self.n))
        codes=torch.tensor([[[i in l,i in l,i in o,i in r] for i in range(24)]
                            for l,o,r,together in choices],device='cuda').transpose(0,1)
        z[...,self.offset:,:]=torch.where(codes[:,None,:,None,None,:,None],
                               self.changed.unsqueeze(2),z[...,self.offset:,:])
        for j,(l,o,r,together) in enumerate(choices):
            if together:
                assert self.reference is not None and len(r)==24
                z[:,:,j,...,-1:,:]=self.reference
        cache=DynamicCache()
        for i,(key,value) in enumerate(raw):cache.update(key,value,i)
        return cache

    def generate(self,choices):
        past=self.initial(choices)
        nxt=torch.full((len(choices)*self.n,1),28,device='cuda')
        outputs=[]
        for _ in range(4):
            out=self.s.m(nxt,past_key_values=past,use_cache=True,logits_to_keep=1)
            past=out.past_key_values
            y,g=take(out.logits)
            outputs.append((y,g))
            nxt=y[:,None]
        return tuple(torch.stack(v,1).view(len(choices),self.n,4) for v in zip(*outputs))

    def sweep(self,mode,width):
        jobs=list(plans(mode).values())
        data=[self.generate(jobs[i:i+width]) for i in range(0,len(jobs),width)]
        ids,gap=(torch.cat(t).transpose(0,1) for t in zip(*data))
        assert torch.isfinite(gap).all()
        return dict(ids=ids.tolist(),gap=gap.tolist())


@torch.inference_mode()
def main(bs=90,width=5,pilot=False):
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=dict(metadata(),dtype='torch.float32',attention='math',tf32=False)
    with sdpa_kernel(SDPBackend.MATH):
        for tag,prefix in PROMPTS.items():
            s.prefix=prefix
            s.validated.clear()
            s.template=s.t.encode(prefix,add_special_tokens=False)
            rows=test()[:bs] if pilot else test()
            result=dict(meta=meta,tag=tag,prefix=prefix,rows=rows,bs=bs,width=width,plans={m:plans(m) for m in MODES},
                        background=BACKGROUND,parts=[])
            banks={key:Banks(s,key) for key in BACKGROUND}
            for bank in banks.values():
                for mode in MODES:bank.prepare(mode)
            result['checks']={k:v.checks for k,v in banks.items()}
            for i in range(0,len(rows),bs):
                part=rows[i:i+bs]
                actual,ids,gaps=ordinary(s,part)
                obs=dict(native=dict(ids=ids,gap=gaps),runs={})
                for key,bank in banks.items():
                    obs['runs'][key]={}
                    for mode in MODES:
                        bank.batch(part,mode,actual)
                        q=obs['runs'][key][mode]=bank.sweep(mode,width)
                        if mode=='token':
                            loc=list(plans(mode)).index('actual')
                            mismatch=sum(x!=y[loc] for x,y in zip(ids,q['ids']))
                            print(tag,key,'all entries',mismatch,flush=True)
                        print(tag,i,key,mode,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                result['parts'].append(obs)
                del actual
            if not pilot:archive(HERE/'data'/f'partition_{tag}.json.gz',result)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
