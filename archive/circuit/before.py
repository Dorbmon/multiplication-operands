"""Expose earlier keys and values separately by attention head during free generation."""
import sys
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

from before_plan import (HERE,test,development,BACKGROUND,PROMPTS,BLOCKS,EARLY,plans,
                         references,select,display)
from partition import Banks,Model,archive,metadata,take,hooks
from engine import rotate_half


class Low(Banks):
    def initialize(self,jobs):
        k,n=len(jobs),self.n
        codes=torch.tensor(jobs,dtype=torch.long,device='cuda')
        # Gather three versions of the right position. The left two entries
        # of every variable trajectory are always those of the requested n.
        place=self.offset+3
        bank=self.library['token'][1]
        fixed=self.fixed[...,place,:].expand(-1,-1,n,-1,-1)
        one=bank[:,:,:1,:,0].expand_as(fixed)
        source=torch.stack((fixed,self.changed[...,3,:],one),dim=2)
        low=self.initial([((),(),(),False)]*k+[(EARLY,(),(),False)]*k)
        heads=torch.arange(14,device='cuda')
        self.versions={}
        self.R=place
        for i in EARLY:
            layer=low.layers[i]
            choices=[]
            for a,x in enumerate((layer.keys,layer.values)):
                old=source[i,a].index_select(0,codes[:,0])
                x[k*n:,:,place]=old.flatten(0,1)
                if i in BLOCKS:
                    mask=codes[:,2+2*BLOCKS.index(i)+a,None]>>heads&1
                    alt=source[i,a].index_select(0,codes[:,1])
                    value=torch.where(mask[:,None,:,None].bool(),
                                      alt.index_select(2,heads//7),old.index_select(2,heads//7))
                    choices.append(value.flatten(0,1))
            if choices:self.versions[i]=choices
        return low

    def edit(self,layer,low,h,kw,i,count):
        # Hold the fixed query trajectory untouched. After appending the new
        # position, form the exact same attention call on the other half
        # with a separate choice of K,V at R for each head.
        att=layer.self_attn
        pos=kw['position_embeddings']
        projected=[]
        def save(m,a,y):projected.append(y[count:])
        def replace(m,args):
            x=args[0]
            assert len(projected)==1 and x.shape==(2*count,1,896)
            q=projected[0].view(count,14,1,64)
            q=q*pos[0]+rotate_half(q)*pos[1]
            history=low.layers[i]
            k,v=[t[count:].repeat_interleave(7,dim=1) for t in (history.keys,history.values)]
            def read():
                return F.scaled_dot_product_attention(q,k,v,scale=att.scaling).reshape(count,1,896)
            self.err=torch.maximum(self.err,(read()-x[count:]).abs().amax())
            k[:,:,self.R],v[:,:,self.R]=self.versions[i]
            return (torch.cat((x[:count],read())),)
        with hooks() as add:
            add(att.q_proj,save)
            add(att.o_proj,replace,pre=True)
            return layer(h,past_key_values=low,**kw)

    def run(self,jobs):
        k,n=len(jobs),self.n
        low=self.initialize(jobs)
        upper=self.initial([((16,),(),(16,),False)]*k)
        net=self.s.m.model
        block=net.layers[16]
        now=torch.full((k*n,1),28,device='cuda')
        answers=[]
        for t in range(4):
            pos=torch.tensor([self.base.shape[-1]+t],device='cuda')
            h=net.embed_tokens(now.repeat(2,1))
            kw=dict(position_ids=pos[None],cache_position=pos,attention_mask=None,
                    use_cache=True,position_embeddings=net.rotary_emb(h,pos[None]))
            for i,layer in enumerate(net.layers[:16]):
                if i in BLOCKS:h=self.edit(layer,low,h,kw,i,k*n)
                else:h=layer(h,past_key_values=low,**kw)
            fixed,x=h.chunk(2,dim=0)
            with hooks() as put:
                put(block.input_layernorm,lambda m,args:(fixed,),pre=True)
                x=block(x,past_key_values=upper,**kw)
            for layer in net.layers[17:]:
                x=layer(x,past_key_values=upper,**kw)
            y,g=take(self.s.m.lm_head(net.norm(x)))
            now=y[:,None]
            answers.append((y.view(k,n),g.view(k,n)))
        return [torch.stack(v,-1) for v in zip(*answers)]

    def evaluate(self,width,plan):
        self.err=torch.zeros((),device='cuda')
        vals=list(plan.values())
        data=[self.run(vals[i:i+width]) for i in range(0,len(vals),width)]
        ids,gap=(torch.cat(t).transpose(0,1) for t in zip(*data))
        assert torch.isfinite(gap).all() and self.err<.0001
        return dict(ids=ids.tolist(),gap=gap.tolist(),error=float(self.err))


@torch.inference_mode()
def main(bs=36,width=9,pilot=False):
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=dict(metadata(),dtype='torch.float32',attention='math',tf32=False)
    chosen=None
    with sdpa_kernel(SDPBackend.MATH):
        for tag in (['original'] if pilot else ['dev',*PROMPTS]):
            prefix=PROMPTS['original' if tag=='dev' else tag]
            s.prefix=prefix
            s.validated.clear()
            s.template=s.t.encode(prefix,add_special_tokens=False)
            rows=development() if tag=='dev' else test()
            if pilot:
                rows=rows[:bs]
                chosen=[0,1]
            plan=plans(chosen)
            out=dict(meta=meta,tag=tag,prefix=prefix,rows=rows,bs=bs,width=width,
                     chosen=chosen,plan=plan,background=BACKGROUND,parts=[])
            banks={k:Low(s,k) for k in BACKGROUND}
            for bank in banks.values():bank.prepare('token')
            out['checks']={k:v.checks for k,v in banks.items()}
            for i in range(0,len(rows),bs):
                part={}
                for key,bank in banks.items():
                    bank.batch(rows[i:i+bs],'token',bank.fixed)
                    part[key]=bank.evaluate(width,plan)
                    print(tag,i,key,time.ctime(),torch.cuda.max_memory_allocated()/2**30,
                          part[key]['error'],flush=True)
                    if pilot:
                        import gzip,json
                        with gzip.open(HERE/'data'/f'conflict_{tag}.json.gz') as f:
                            earlier=json.load(f)
                        for a,b in references().items():
                            j=list(earlier['plans']).index(b)
                            k=list(plan).index(a)
                            ref=[r[j] for q in earlier['parts'] for r in q[key]['ids']]
                            diff=sum(v[k]!=w for v,w in zip(part[key]['ids'],ref))
                            print('reference',a,diff)
                            assert not diff
                        return
                out['parts'].append(part)
            archive(HERE/'data'/f'before_{tag}.json.gz',out)
            if tag=='dev':
                chosen=select(out)
                print('selected',display(chosen),flush=True)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
