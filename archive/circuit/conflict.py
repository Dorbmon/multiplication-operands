"""Generate with competing multiplier inputs to the answer residual and attention."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from conflict_plan import HERE,test,BACKGROUND,PROMPTS,designs,plan_batches,streams
from partition import Banks,Model,archive,metadata,take,hooks


class Competing(Banks):
    def run(self,cases,requested):
        owners,lower,override,groups=streams(cases)
        k,n=len(cases),self.n
        ix=lambda a:torch.tensor(a,dtype=torch.long,device='cuda')
        repeat=ix(owners)
        fixed=ix([q[0] for q in groups])
        low=self.initial(lower)
        if override:
            # All nine candidates have the fixed left at their R entry.
            # Left entries in each of the nine skips are the requested ones.
            src=ix([d-1 for j,d in override])
            dst=(ix([j for j,d in override])[:,None]*n+torch.arange(n,device='cuda')).flatten()
            bank=self.library['token'][1]
            for i in range(16):
                layer=low.layers[i]
                for a,kv in enumerate((layer.keys,layer.values)):
                    values=bank[i,a,:,:,0].index_select(0,src).repeat_interleave(n,0)
                    kv[:,:,-1].index_copy_(0,dst,values)
        cache=self.initial([((16,),(),(16,),False)]*k)
        net=self.s.m.model
        block=net.layers[16]
        rows=torch.arange(n,device='cuda')
        omitted=(torch.arange(1,10,device='cuda')[:,None]!=requested).unsqueeze(-1)
        tokens=torch.full((k,n),28,device='cuda')
        answers=[]
        for t in range(4):
            pos=ix([self.base.shape[-1]+t])
            h=net.embed_tokens(tokens.index_select(0,repeat).reshape(-1,1))
            kw=dict(position_ids=pos[None],cache_position=pos,attention_mask=None,
                    use_cache=True,position_embeddings=net.rotary_emb(h,pos[None]))
            for layer in net.layers[:16]:
                h=layer(h,past_key_values=low,**kw)
            h=h.view(len(owners),n,-1)
            fixed_input=h.index_select(0,fixed).reshape(k*n,1,-1)
            def skip(i,source,mask):
                if source not in ('mean','omit','timed'):return h[i+1]
                candidates=h[i+1:i+10]
                if source=='omit':return (candidates*omitted).sum(0)/8
                if mask&(1<<t):return candidates[requested-1,rows]
                return candidates.mean(0)
            r=torch.cat([skip(*g) for g in groups],0)[:,None]
            # The skip is the only input at 16 that can depend on the
            # variable before 16 at this step, given the generated history.
            with hooks() as put:
                put(block.input_layernorm,lambda m,args:(fixed_input,),pre=True)
                r=block(r,past_key_values=cache,**kw)
            for layer in net.layers[17:]:
                r=layer(r,past_key_values=cache,**kw)
            y,g=take(self.s.m.lm_head(net.norm(r)))
            tokens=y.view(k,n)
            answers.append((tokens,g.view(k,n)))
        return [torch.stack(d,-1) for d in zip(*answers)]

    def evaluate(self,width,rows):
        b=torch.tensor(rows,device='cuda')[:,1]
        results=[self.run(names,b) for names in plan_batches(width)]
        ids,gap=(torch.cat(z).transpose(0,1) for z in zip(*results))
        assert torch.isfinite(gap).all()
        return dict(ids=ids.tolist(),gap=gap.tolist())


@torch.inference_mode()
def main(bs=42,width=20,pilot=False):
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
            banks={k:Competing(s,k) for k in BACKGROUND}
            for bank in banks.values():bank.prepare('token')
            out['checks']={k:v.checks for k,v in banks.items()}
            for i in range(0,len(rows),bs):
                part={}
                for key,bank in banks.items():
                    now=rows[i:i+bs]
                    bank.batch(now,'token',bank.fixed)
                    part[key]=bank.evaluate(width,now)
                    print(tag,i,key,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                    if pilot:
                        import gzip,json
                        with gzip.open(HERE/'data'/f'access_{tag}.json.gz') as f:
                            earlier=json.load(f)
                        answers=part[key]['ids']
                        col=list(designs()).index
                        for q,v in [('match','3'),('fixed','1')]:
                            ids=[u[int(v)] for z in earlier['parts'] for u in z[key]['token']['ids']]
                            diff=sum(x[col(q)]!=w for x,w in zip(answers,ids))
                            print('reference',q,v,diff)
                            assert not diff
                        assert all(x[col('match')]==x[col(str(b))] and x[col('mean')]==x[col('time0')]
                                   for x,(_,b) in zip(answers,now,strict=True))
                        return
                out['parts'].append(part)
            if not pilot:archive(HERE/'data'/f'conflict_{tag}.json.gz',out)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
