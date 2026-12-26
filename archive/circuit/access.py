"""Mix only lower-prefix dependencies at the entrance to attention 16."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from access_plan import HERE,test,BACKGROUND,MODES,PROMPTS,designs,dependencies
from partition import Banks,Model,archive,metadata,take,hooks


class Separate(Banks):
    def run(self,cases):
        lower,owners,xidx,qidx,kvidx=dependencies(cases)
        k,n=len(cases),self.n
        ix=lambda a:torch.tensor(a,dtype=torch.long,device='cuda')
        sources=ix(owners)
        xidx=ix(xidx)
        qidx=ix(qidx)
        kvidx=ix(kvidx)
        hs=torch.arange(14,device='cuda')
        low_cache=self.initial(lower)
        cache=self.initial([((16,),(),(16,),False)]*k)
        net=self.s.m.model
        block=net.layers[16]
        a=block.self_attn
        tokens=torch.full((k,n),28,device='cuda')
        answers=[]
        for t in range(4):
            pos=ix([self.base.shape[-1]+t])
            h=net.embed_tokens(tokens.index_select(0,sources).reshape(-1,1))
            kw=dict(position_ids=pos[None],cache_position=pos,attention_mask=None,
                    use_cache=True,position_embeddings=net.rotary_emb(h,pos[None]))
            for layer in net.layers[:16]:
                h=layer(h,past_key_values=low_cache,**kw)
            # Multiple lower histories share a sequence of tokens, but each
            # has its own cache through block 15. Project from each history.
            normal=block.input_layernorm(h)
            kv=normal.view(-1,n,1,896).index_select(0,kvidx).reshape(-1,1,896)
            allq=a.q_proj(normal).view(-1,n,14,64).transpose(1,2)
            q=allq[qidx,hs].transpose(1,2).reshape(-1,1,896)
            r=h.view(-1,n,1,896).index_select(0,xidx).reshape(-1,1,896)
            with hooks() as put:
                put(a.q_proj,lambda m,args,out:q)
                for proj in (a.k_proj,a.v_proj):
                    put(proj,lambda m,args:(kv,),pre=True)
                r=block(r,past_key_values=cache,**kw)
            for layer in net.layers[17:]:
                r=layer(r,past_key_values=cache,**kw)
            y,g=take(self.s.m.lm_head(net.norm(r)))
            tokens=y.view(k,n)
            answers.append((tokens,g.view(k,n)))
        return [torch.stack(d,-1) for d in zip(*answers)]

    def evaluate(self,width):
        jobs=list(designs().values())
        results=[self.run(jobs[i:i+width]) for i in range(0,len(jobs),width)]
        ids,gap=(torch.cat(z).transpose(0,1) for z in zip(*results))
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
            out=dict(meta=meta,tag=tag,prefix=prefix,rows=rows,bs=bs,width=width,
                     plans=designs(),background=BACKGROUND,parts=[])
            banks={k:Separate(s,k) for k in BACKGROUND}
            for bank in banks.values():
                for mode in MODES:bank.prepare(mode)
            out['checks']={k:v.checks for k,v in banks.items()}
            for i in range(0,len(rows),bs):
                part={}
                for key,bank in banks.items():
                    part[key]={}
                    for mode in MODES:
                        bank.batch(rows[i:i+bs],mode,bank.fixed)
                        part[key][mode]=bank.evaluate(width)
                        print(tag,i,key,mode,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                        if pilot:
                            import gzip,json
                            from access_plan import references
                            with gzip.open(HERE/'data'/f'partition_{tag}.json.gz') as f:
                                earlier=json.load(f)
                            for p,r in references().items():
                                ref=list(earlier['plans'][mode]).index(r)
                                ids=[u[ref] for z in earlier['parts'] for u in z['runs'][key][mode]['ids']]
                                col=list(designs()).index(p)
                                diff=sum(yy[col]!=w for yy,w in zip(part[key][mode]['ids'],ids))
                                print('reference',p,r,diff)
                                assert not diff
                            return
                out['parts'].append(part)
            if not pilot:archive(HERE/'data'/f'access_{tag}.json.gz',out)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
