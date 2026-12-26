"""Granite interaction scan with independent module-level free replays."""
import hashlib
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as attention

from mix_plan import (ROOT,KEYS,READ,SITES,BITS,FULL,BASE,PARTS,PREFIXES,rows,settings,
                      choose,plans,name)
from run import Model,archive,hooks
from batches import Resume


def add(x):return x[1]+x[2]-x[0]


def rotate(x,cos,sin):
    a,b=x.chunk(2,-1)
    return x*cos+torch.cat((-b,a),-1)*sin


class Trial:
    """Up to the equals sign all three edits see only the original prompt."""
    def __init__(self,s,tag,part):
        self.s=s
        self.net=s.m.model
        self.n=n=len(part)
        self.X,self.F,self.mem,self.terms={},{},{},{}
        self.checks={}
        self.notes={}
        prefix=PREFIXES[tag]
        groups=list(zip(*[[(a,b),(m,b),(a,d),(m,d)] for a,b,m,d in part]))
        inputs=[]
        for group in groups:
            for a,b in group:
                tokens=s.encode(prefix+f'{a}*{b}=')
                assert tokens==s.encode(prefix)+s.encode(str(a))+s.encode('*')+s.encode(str(b))+s.encode('=')
                assert s.encode(prefix+f'{a}*{b}={a*b}\n')==tokens+s.answers[a*b-100]+s.nl
                inputs.append(tokens)
        src=torch.tensor(inputs,device='cuda')
        self.e=src.shape[1]-1
        self.cursor=src[:n,-1:]
        self.truth=torch.tensor([s.answers[m*d-100][0] for a,b,m,d in part],device='cuda')
        self.L=self.e-3
        self.R=self.e-1
        self.cache=self.net(src[:,:-1],use_cache=True).cache
        values=self.cache.layers[READ].values.unflatten(0,(4,n))
        # The clean fourth equation is absent from both donor assignments.
        self.left=values[1,:,:,self.L].clone()
        self.right=values[2,:,:,self.R].clone()
        assert self.left.shape==self.right.shape==(n,8,64)
        self.index=torch.arange(n,device='cuda')

    def select(self,y):
        assert y.shape[1]==1
        return y[:,0].unflatten(0,(len(BASE),self.n))[[0,4,5,6]].clone()

    def cache_for(self,count,original):
        if not original:
            assert self.cache.get_seq_length()==self.e+2
            self.cache.crop(-2)
        assert self.cache.get_seq_length()==self.e
        ix=self.index.repeat(count)
        if original:
            assert count==len(BASE)
            ix[:4*self.n]=torch.arange(4*self.n,device='cuda')
        self.cache.batch_select_indices(ix)
        v=self.cache.layers[READ].values.unflatten(0,(count,self.n))
        if original:
            v[[4,6],:,:,self.L]=self.left
            v[[5,6],:,:,self.R]=self.right
            v[7,:,:,self.R]=v[0,:,:,self.R].clone()
            for j in range(READ+1,40):
                layer=self.cache.layers[j]
                mem=[]
                for x in (layer.keys,layer.values):
                    t=x.unflatten(0,(count,self.n))
                    assert torch.equal(t[4:],t[0].expand_as(t[4:]))
                    mem.append(t[0].clone())
                self.mem[j]=mem
        else:
            v[:,:,:,self.L]=self.left
            v[:,:,:,self.R]=self.right

    def record(self):
        self.cache_for(len(BASE),True)
        def save_angle(m,a,kw):
            self.rotation=tuple(x[0,0].clone() for x in kw['position_embeddings'])
        def save_final(m,a):
            self.last=self.select(a[0])
        with hooks() as put:
            for site in SITES:
                layer=self.s.layers[int(site[1:])]
                att=site.startswith('A')
                norm=layer.input_layernorm if att else layer.post_attention_layernorm
                module=layer.self_attn if att else layer.mlp
                def before(m,a,site=site):self.X[site]=self.select(a[0])
                def after(m,a,h,site=site,att=att):
                    self.F[site]=self.select(h[0] if att else h)
                put(norm,before,pre=True)
                put(module,after)
            put(self.s.layers[35].self_attn,save_angle,pre=True,kw=True)
            put(self.net.norm,save_final,pre=True)
            out=self.s.m(self.cursor.repeat(len(BASE),1),cache=self.cache,
                         use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        a=out.logits[:,-1].argmax(-1,keepdim=True)
        out=self.s.m(a,cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        b=out.logits[:,-1].argmax(-1,keepdim=True)
        self.ordinary=torch.cat([a,b],1).unflatten(0,(len(BASE),self.n))
        assert torch.equal(self.ordinary[0],self.ordinary[-1])

    def function(self,site,x):
        j=int(site[1:])
        layer=self.s.layers[j]
        if site.startswith('M'):return layer.mlp(layer.post_attention_layernorm(x))
        z=layer.input_layernorm(x)
        a=layer.self_attn
        def proj(fn):return fn(z).reshape(len(x),self.n,8,-1,64)
        q=rotate(proj(a.q_proj),*self.rotation)
        k=rotate(proj(a.k_proj),*self.rotation)
        def join(old,new):
            return torch.cat((old.unsqueeze(0).expand(len(x),-1,-1,-1,-1),new),-2)
        u,v=self.mem[j]
        # Five queries of a key/value group share the same prefix. All five
        # occur at E, with the identical allowed attention window through E.
        y=attention(q,join(u,k),join(v,proj(a.v_proj)),scale=a.scaling)
        return a.o_proj(y.reshape_as(x))

    def analyze(self):
        errors=[]
        for site in SITES:
            x,t=self.X[site],self.F[site]
            y=self.function(site,torch.cat([x,add(x)[None]]))
            errors.append((y[:4]-t).abs().max())
            p=y[4].clone()
            term=self.terms[site]=dict(source=p-add(t),plus=p,response=t[3]-p)
            if site.startswith('M'):
                layer=self.s.layers[int(site[1:])]
                m=layer.mlp
                z=layer.post_attention_layernorm(x[:3])
                g=m.act_fn(m.gate_proj(z))
                v=m.up_proj(z)
                term['cross']=m.down_proj((g[1]-g[0])*(v[2]-v[0])+(g[2]-g[0])*(v[1]-v[0]))
            self.notes[site]={k:y.norm(dim=-1).tolist() for k,y in term.items() if k!='plus'}
        self.checks['function']=float(torch.stack(errors).max())
        self.checks['start']=float((self.X['M34'][3]-add(self.X['M34'])).abs().max())

    def sweep(self):
        # The bit added at this step is the next most significant bit.
        # Compute both choices from one evaluation of the changed residual.
        size=max(1,640//self.n)
        x=self.X['M34'][3:4]
        errors=[]
        for j,site in enumerate(SITES):
            assert len(x)==BITS[site]
            scale=self.s.layers[int(site[1:])].residual_multiplier
            s=self.terms[site]['source']
            parts=[]
            for u in x.split(size):
                f=self.function(site,u)
                parts.append(torch.cat([u+(f-s)*scale,u+f*scale]))
            off,on=zip(*(block.chunk(2) for block in parts))
            x=torch.cat((*off,*on))
            ref=self.X[SITES[j+1]] if j+1<len(SITES) else self.last
            errors.extend([(x[0]-add(ref)).abs().max(),(x[-1]-ref[3]).abs().max()])
        self.checks['linear']=float(torch.stack(errors[::2]).max())
        self.checks['joint']=float(torch.stack(errors[1::2]).max())
        ids,margins=[],[]
        assert len(x)==FULL+1
        for u in x.split(size):
            z=self.s.m.lm_head(self.net.norm(u))/self.s.c.logits_scaling
            idx=self.truth[None,:,None].expand(len(u),-1,1)
            score=z.gather(-1,idx).squeeze(-1)
            ids.append(z.argmax(-1))
            z.scatter_(-1,idx,-torch.inf)
            margins.append(score-z.max(-1).values)
            del z
        self.ids=torch.cat(ids).T
        self.margins=torch.cat(margins).T
        assert torch.isfinite(self.margins).all()
        self.checks['winner']=int((self.ids[:,FULL]!=self.ordinary[6,:,0]).sum())

    def replay(self,group):
        self.cache_for(len(group),False)
        with hooks() as put:
            for site in SITES:
                layer=self.s.layers[int(site[1:])]
                att=site.startswith('A')
                m=layer.self_attn if att else layer.mlp
                term=self.terms[site]
                zeros=torch.zeros_like(term['source'])
                offsets,clamp=[],[]
                for mode,p in group:
                    lock=False
                    u=zeros
                    if mode=='mask' and not (p&BITS[site]):u=-term['source']
                    elif mode=='hold' and site=='M34':
                        lock=True
                        u=self.F[site][('base','left','right').index(p)]
                    elif mode=='both' and p==site:
                        lock=True
                        u=add(self.F[site])
                    elif mode=='stop' and p in (site,'all'):
                        lock=True
                        u=term['plus']
                    elif mode=='minus' and not att and p in (site,'all'):u=-term['cross']
                    elif mode=='just':u=term.get('cross',zeros)-term['source']
                    offsets.append(u)
                    clamp.append(lock)
                offset=torch.cat(offsets)
                flags=torch.tensor(clamp,device='cuda').repeat_interleave(self.n)[:,None]
                def edit(m,a,h,att=att,offset=offset,flags=flags):
                    w=h[0] if att else h
                    assert w.shape[1]==1
                    y=torch.where(flags,offset,w[:,0]+offset)[:,None]
                    return (y,*h[1:]) if att else y
                put(m,edit)
            out=self.s.m(self.cursor.repeat(len(group),1),cache=self.cache,
                         use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        a=out.logits[:,-1].argmax(-1,keepdim=True)
        # Same two donor values at the next query. No layer output edits.
        out=self.s.m(a,cache=self.cache,use_cache=True,logits_to_keep=1)
        self.cache=out.cache
        b=out.logits[:,-1].argmax(-1,keepdim=True)
        return torch.cat([a,b],1).unflatten(0,(len(group),self.n))

    def run(self,plan,width):
        self.record()
        self.analyze()
        self.sweep()
        rec=dict(ordinary=self.ordinary.transpose(0,1).tolist(),ids=self.ids.tolist(),
                 margins=self.margins.tolist(),checks=self.checks,terms=self.notes)
        if plan:
            jobs=list(plan.values())
            answers=torch.cat([self.replay(jobs[i:i+width]) for i in range(0,len(jobs),width)])
            rec['answers']=answers.transpose(0,1).tolist()
            self.checks['same']=int((answers[0]!=self.ordinary[6]).any(1).sum())
            self.checks['matched']=sum(int((answers[j,:,0]!=self.ids[:,t]).sum())
                                      for j,(m,t) in enumerate(jobs) if m=='mask')
        return rec


@torch.inference_mode()
def main(key,bs=20,width=12,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    original=settings(key)
    s=Model(key)
    s.m.float()
    digest=hashlib.sha256()
    for file in ('mixing.py','mix_plan.py','run.py','scheme.py','../circuit/source_plan.py'):
        digest.update((ROOT/file).read_bytes())
    selected={}
    with sdpa_kernel(SDPBackend.MATH):
        for tag in PARTS:
            panel=rows(tag)
            if pilot:panel=panel[:bs]
            jobs=plans(selected) if selected else {}
            meta=dict(s.meta(),dtype='float32',attention='math',tf32=False,prefix=PREFIXES[tag])
            meta['verified_bf16_logits']=meta.pop('verified_logits')
            out=dict(key=key,meta=meta,tag=tag,choice=original,cases=panel,bs=bs,width=width,
                     sites=SITES,plan=jobs)
            step=Resume(name(key,tag),dict(source=digest.hexdigest(),**out),['scoring'])
            out['parts']=[]
            for i in range(0,len(panel),bs):
                def collect():return Trial(s,tag,panel[i:i+bs]).run(jobs,width)
                part=collect() if pilot else step(i,collect)
                print(key,tag,i,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,part['checks'],flush=True)
                out['parts'].append(part)
            if tag=='dev':
                def get(k):return np.concatenate([p[k] for p in out['parts']])
                selected=choose(get('ids'),get('margins'),[s.answers[m*d-100][0] for a,b,m,d in panel])
                print(key,selected,flush=True)
            out['selected']=selected
            if not pilot:archive('mixing_'+key,tag,out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
