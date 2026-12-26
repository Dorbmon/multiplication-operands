"""Follow the stored donor effect to the units prediction in Qwen4."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,build_attention_mask_from_topk,repeat_kv,
)

from history_plan import ROOT,DATA,PROMPTS,COUNT,BITS,ORDERED,rows,encode,inputs
from reset import Reset,Model,Resume,hooks,set_prefix


def check(x,y,where):
    if not torch.equal(x,y):
        raise AssertionError((where,x.shape,y.shape,int((x!=y).sum()),float((x.float()-y.float()).abs().max())))


class Capture(Reset):
    """Recompute only the units step. Earlier tokens come from the archived free runs."""
    def collect(self,part,prior,reference):
        s=self.s
        n=len(part)
        padded=part+part[-1:]*(self.bs-n)
        facts=[[(d[j],d[k]) for d in padded] for j,k in [(0,1),(0,2),(3,5),(4,5)]]
        x=torch.stack([s.batch(f) for f in facts+[facts[0]]*(self.num-4)])
        x=torch.nn.functional.pad(x,(0,3),value=s.nl[0])
        x[:,:n,self.h:self.t+1]=torch.tensor(prior[:,:,:2],device='cuda')
        if n<self.bs:x[:,n:]=x[:,n-1:n].clone()
        self.step=2
        self.nv=self.no=self.ne=0
        anchors={}
        kwargs={}
        def collect(i):
            def save(m,args,kw):
                assert kw.get('cache') is None and m.ple is None
                # Use the ordinary layout for the native attention calls.
                kwargs[i]=kw
                block=self.group(args[0])[ORDERED,:n].unflatten(0,(2,4)).transpose(1,2).flatten(1,2)
                check(block[0,:,:s.e],block[1,:,:s.e],('before E',i))
                if i==33:check(block[0,:,self.h:self.t+1],block[1,:,self.h:self.t+1],'H and T after M32')
                anchors[i]=block.contiguous()
            return save
        with hooks() as add:
            self.install(add)
            for i in range(33,40):add(s.layers[i],collect(i),pre=True,kw=True)
            seq=torch.cat((x,x[self.matched])).flatten(0,1)
            h=self.group(s.m.model(seq,use_cache=False).last_hidden_state)
            scores=s.m.lm_head(h[:self.num,:,self.t].contiguous())
            y=scores.argmax(-1)
            check(y[:,:n],torch.tensor(prior[:,:,2],device='cuda'),'original predictions')
            check(scores[:,:n,s.digits+s.nl].float(),torch.tensor(reference,device='cuda'),'original logits')
        assert self.ne==1 and self.nv==self.no==2 and len(anchors)==7
        return anchors,kwargs


def pad(x,n):
    if len(x)==n:return x
    return torch.cat((x,x[:1].expand(n-len(x),*x.shape[1:])))


def inject(x,skip,weights):
    return skip+(x.unsqueeze(-2)*weights.unsqueeze(-1)).flatten(-2)


def local(layer,x):
    z,skip,w=layer.mlp_hyper_connection(x)
    return inject(layer.mlp(z),skip,w)


class Final:
    """Reuse K and V for earlier positions in the last short attention layer."""
    def __init__(self,block,bank,kw,T,mask,B):
        self.B=B
        self.T=T
        self.layer=block
        self.a=a=block.self_attn
        self.width=bank.shape[-2]
        assert a.config.indexer_budget>self.width and mask.shape[-1]==self.width
        assert mask.dtype==torch.bool
        check(mask[:,:,T],(torch.arange(self.width,device='cuda')<=T).expand_as(mask[:,:,T]),'QSA support')
        self.mask=mask[:1,:,:,:]
        self.pos=[]
        for v in kw['position_embeddings']:
            check(v,v[:1].expand_as(v),'angles')
            self.pos.append(v[:1])
        h=pad(bank.flatten(0,1),B)
        z,_,_=block.attn_hyper_connection(h)
        k=a.k_norm(a.k_proj(z).unflatten(-1,(-1,a.head_dim))).transpose(1,2)
        c,s=self.pos
        k=apply_rotary_pos_emb(k,cos=c,sin=s)
        v=a.v_proj(z).unflatten(-1,(-1,a.head_dim)).transpose(1,2)
        self.kv=torch.stack((k,v),1)[:2*bank.shape[1]].unflatten(0,(2,bank.shape[1]))

    def run(self,old,case,e,h):
        # Pack independent requests into tokenwise linear maps. The short
        # attention itself has one T query and the ordinary causal support.
        T,a,B,d=self.T,self.a,self.B,self.a.head_dim
        n=len(old)
        x=pad(old,B*self.width).unflatten(0,(B,self.width))
        z,skip,weights=self.layer.attn_hyper_connection(x)
        q,g=a.q_proj(z).unflatten(-1,(-1,2*d)).chunk(2,-1)
        q=a.q_norm(q).flatten(0,1).unsqueeze(2)
        k=a.k_norm(a.k_proj(z).unflatten(-1,(-1,d))).flatten(0,1).unsqueeze(2)
        v=a.v_proj(z).unflatten(-1,(-1,d)).flatten(0,1)
        c,s=self.pos
        q,k=apply_rotary_pos_emb(q,k,c[:,T:T+1],s[:,T:T+1])
        merged=[]
        for j in range(0,n,B*2):
            r=slice(j,min(n,j+B*2))
            ix=case[r]
            kv=self.kv[0,ix]
            kv[:,:,:,T-2,:]=self.kv[e[r],ix,:,:,T-2,:]
            kv[:,:,:,T-1,:]=self.kv[h[r],ix,:,:,T-1,:]
            kv[:,0,:,T,:]=k[r,:,0]
            kv[:,1,:,T,:]=v[r]
            keys,values=[repeat_kv(u,a.num_key_value_groups) for u in kv.unbind(1)]
            t=scaled_dot_product_attention(q[r],keys,values,attn_mask=self.mask[:,:,T:T+1],scale=a.scaling)
            merged.append(t.squeeze(2).flatten(1))
        y=pad(torch.cat(merged),B*self.width).unflatten(0,(B,self.width))
        z=a.o_proj(y*torch.sigmoid(g.flatten(-2)))
        return local(self.layer,inject(z,skip,weights)).flatten(0,1)[:n]


class History:
    def __init__(self,s,meta,ids,scores,batch):
        self.s=s
        self.capture=Capture(s,batch)
        self.B=self.capture.count*batch
        self.W=self.capture.width
        self.T=self.capture.t
        self.ids=ids
        self.scores=scores
        assert s.meta()==meta and self.T==self.W-2

    def extract(self,indices):
        c=self.capture
        records=[]
        for offset in range(0,len(indices),c.bs):
            part=indices[offset:offset+c.bs]
            assert part[0]%c.bs==0
            bank,kw=c.collect([rows()[j] for j in part],self.ids[:,part],self.scores[:,part,2])
            records.append({i:v.cpu() for i,v in bank.items()})
            del bank
        return {i:torch.cat([v[i] for v in records],1) for i in range(33,40)},kw

    def mixed(self,bank,previous,offsets,before):
        # Low bits select previous choices, new high bits select E then H.
        t,n=self.T,bank.shape[1]
        j=offsets%n
        p=offsets//(n*before)
        e,h=p%2,p//2
        old=previous[offsets%(before*n)]
        return old,j,e,h

    def combine(self,bank,selection):
        t=self.T
        old,j,e,h=selection
        x=bank[0,j]
        x[:,t-2]=bank[e,j,t-2]
        x[:,t-1]=bank[h,j,t-1]
        x[:,t]=old
        return pad(x,self.B)

    def regular(self,block,bank,kwargs,selection):
        # Retain the native full attention or recurrence. Only the final
        # position-wise MLP uses a packed batch of independent T states.
        res=[]
        n=len(selection[0])
        for j in range(0,n,self.B):
            active=[v[j:j+self.B] for v in selection]
            x=self.combine(bank,active)
            z,skip,w=block.attn_hyper_connection(x)
            if block.layer_type=='linear_attention':
                y=block.linear_attn(z,cache=None,attention_mask=kwargs.get('conv_mask'))
            else:
                y=block.self_attn(z,kwargs['position_embeddings'],attention_mask=kwargs.get('attention_mask'),
                                  cache=None)[0]
            t=self.T
            res.append(inject(y[:,t],skip[:,t],w[:,t])[:len(active[0])])
        z=pad(torch.cat(res),self.B*self.W).unflatten(0,(self.B,self.W))
        return local(block,z).flatten(0,1)[:n]

    def score(self,x):
        s=self.s
        z=s.m.model.hyper_connection_mixer(pad(x,self.B*self.W).unflatten(0,(self.B,self.W)))
        z=z.flatten(0,1)[:len(x)]
        # Preserve the shape of the output projection used in Reset.
        c=self.capture
        ids,scores=[],[]
        size=c.num*c.bs
        for v in z.split(size):
            logits=s.m.lm_head(pad(v,size).unflatten(0,(c.num,c.bs))).flatten(0,1)[:len(v)]
            ids.append(logits.argmax(-1))
            scores.append(logits[:,s.digits+s.nl])
        return torch.cat(ids),torch.cat(scores)

    def expand(self,bank,kw):
        n=bank[33].shape[1]
        assert 2*n<=self.B
        t=self.T
        prev=bank[33][0,:,t].contiguous().cuda()
        before=1
        checks=[]
        for i in range(33,40):
            layer=self.s.layers[i]
            fixed=bank[i].cuda()
            size=n*before*(2 if i==33 else 4)
            # Compare live intermediates with a full call on a mixture of
            # uniform and nonuniform settings, before using the shortcut.
            idx=torch.arange(n,device='cuda')
            random=torch.randperm(size,device='cuda',generator=torch.Generator(device='cuda').manual_seed(881+i))
            take=torch.cat((idx,idx+size-n,random[:self.B-2*n]))
            selected=self.mixed(fixed,prev,take,before)
            mask=[]
            with hooks() as add:
                if i==39:
                    def observe(m,args,out):
                        q=fixed.new_empty((1,1,self.W,1))
                        mask.append(build_attention_mask_from_topk(layer.self_attn.config,out,q,self.W))
                    add(layer.self_attn.indexer,observe)
                ref=layer(self.combine(fixed,selected),**kw[i])[:len(take),t].contiguous()
            fast=Final(layer,fixed,kw[i],t,mask[0],self.B) if i==39 else None
            expected=None
            if i<39:
                expected=bank[i+1][:,:,t].flatten(0,1).cuda()
                check(ref[:2*n],expected,('native endpoint',i))
            merged=[]
            for j in range(0,size,self.B*self.W):
                end=min(size,j+self.B*self.W)
                ids=torch.arange(j,end,device='cuda')
                sel=self.mixed(fixed,prev,ids,before)
                out=fast.run(*sel) if fast else self.regular(layer,fixed,kw[i],sel)
                if fast:
                    merged.append(self.score(out))
                else:
                    merged.append(out.clone())
                if j==0:seen=torch.empty_like(ref)
                match=(take>=j)&(take<end)
                seen[match]=out[take[match]-j]
            check(ref,seen,('mixed',i))
            checks.append(len(take))
            if i<39:
                prev=torch.cat(merged)
                check(torch.cat((prev[:n],prev[-n:])),expected,('packed endpoint',i))
            before=size//n
            print('layer',i,size,len(take),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        assert before==COUNT
        return [torch.cat(z).unflatten(0,(COUNT,n)).cpu() for z in zip(*merged)],checks


@torch.inference_mode()
def main(groups,tag,pilot=False,limit=None):
    assert 2<=groups<=26 and groups%2==0
    torch.set_float32_matmul_precision('highest')
    meta,digest,ids,ref,logits=inputs(tag)
    all_scores=np.concatenate([q['scores'] for q in table_parts(tag)],1)
    s=Model('q4')
    set_prefix(s,PROMPTS[tag])
    test=History(s,meta,ids,all_scores,2)
    name='history_q4_'+tag
    source=hashlib.sha256()
    for file in ('history','history_plan','reset','reset_plan','columns','columns_plan','plan'):
        source.update((ROOT/(file+'.py')).read_bytes())
    out=dict(meta=meta,tag=tag,digest=digest,bits=BITS,groups=groups,rows=rows())
    stage=Resume(name+('_pilot' if pilot else ''),dict(out,source=source.hexdigest()),
                 ['consensus','repeat'])
    if limit is not None:
        assert stage.path is not None and not pilot and limit>0
    out['parts']=[]
    for i in range(0,len(rows()),groups):
        part=list(range(i,min(len(rows()),i+groups)))
        def run():
            bank,kw=test.extract(part)
            print('captured',tag,i,len(part),time.ctime(),flush=True)
            (y,z),checks=test.expand(bank,kw)
            loc=[0,-1]
            # Select the groups separately from the token index. Mixed
            # NumPy advanced indexing can put the groups before endpoints.
            reference=ref[:,part][:,:,:,2].reshape(2,-1)
            expected=logits[:,part][:,:,:,2].reshape(2,-1,11)
            assert np.array_equal(y[loc].numpy(),reference)
            assert np.array_equal(z[loc].float().numpy(),expected)
            assert z.dtype==torch.bfloat16 and torch.isfinite(z).all()
            return dict(n=len(part),checks=checks,ids=encode(y.numpy(),'<i4'),
                        scores=encode(z.view(torch.uint16).numpy(),'<u2'))
        out['parts'].append(run() if pilot else stage(i,run))
        print('history',tag,i,len(rows()),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
        if limit and len(out['parts'])>=limit and part[-1]+1<len(rows()):
            print('Partial result in the batch cache only',flush=True)
            return
    file=DATA/(name+'.json.gz')
    tmp=file.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(out,allow_nan=False,separators=(',',':')).encode(),
                                  compresslevel=4,mtime=0))
    tmp.replace(file)


def table_parts(tag):
    from plan import table
    return table('reset_q4_'+tag)['parts']


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2],limit=int(sys.argv[3]) if len(sys.argv)>3 else None)
