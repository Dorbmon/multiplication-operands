"""Trace how the hundreds position changes a units prediction in Qwen4."""
from hashlib import sha256
import gzip,json,sys,time
import numpy as np
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor

from history import (History,Final,pad,inject,local,check,rows,ROOT,DATA,PROMPTS,Model,
                     Resume,hooks,set_prefix,encode,inputs,table_parts,build_attention_mask_from_topk)
from signal_plan import LABELS,PARTS,SITES,PREVIOUS

class Signals(History):
    def change(self,i,bank,kw,old):
        """Return T after this block for all 128 component and 64 head conditions."""
        n=len(old)
        B,T=self.B,self.T
        assert 2*n<=B and n==bank.shape[1]
        layer=self.s.layers[i]
        att=layer.linear_attn
        assert att.num_v_heads==32 and att.head_v_dim==128
        x=bank[0].repeat(2,1,1)
        x[n:,T-1]=bank[1,:,T-1]
        x[:n,T]=old
        x[n:,T]=old
        buf={}
        original=vendor.torch_chunk_gated_delta_rule
        def save(q,k,v,g,beta,**kwargs):
            assert q.shape[:2]==(B,self.W) and kwargs['initial_state'] is None
            for j,p in enumerate([q,k,v,g,beta]):
                check(p[:n,:T-1],p[n:2*n,:T-1],('earlier',i,j))
                if j>=3:check(p[:n,T],p[n:2*n,T],('local controls',i,j))
            buf['core']=[p[:2*n].contiguous().clone() for p in (q,k,v,g,beta)]
            buf['kwargs']=kwargs
            return original(q,k,v,g=g,beta=beta,**kwargs)
        def project(m,a):
            buf['heads']=a[0][:2*n,T].contiguous().clone()
        def gate(m,a):
            g=a[1].reshape(B,self.W,-1,128)[:2*n,T]
            check(g[:n],g[n:],('gate',i))
            buf['gates']=g[:n].contiguous().clone()
        def branch(m,a,y):
            for k,b in zip(('skip','scale'),y[1:],strict=True):
                check(b[:n,T],b[n:2*n,T],(k,i))
                buf[k]=b[:n,T].contiguous().clone()
        with hooks() as add:
            add(att.out_proj,project,pre=True)
            add(att.norm,gate,pre=True)
            add(layer.attn_hyper_connection,branch)
            try:
                vendor.torch_chunk_gated_delta_rule=save
                native=layer(pad(x,B),**kw)[:2*n,T].contiguous().clone()
            finally:
                vendor.torch_chunk_gated_delta_rule=original
        head=buf['heads'].reshape(2,n,32,128)
        chunks=[]
        for first in range(0,128*n,B):
            ids=pad(torch.arange(first,min(first+B,128*n),device='cuda'),B)
            label,j=ids//n,ids%n
            q,k,v,g,b=[u[j] for u in buf['core']]
            for bit,(arr,source,at) in enumerate(zip((q,k,v,k,v,g,b),(0,1,2,1,2,3,4),
                                                     [T]*3+[T-1]*4,strict=True)):
                arr[:,at]=buf['core'][source][j+((label>>bit)&1)*n,at]
            h,_=original(q,k,v,g=g,beta=b,**buf['kwargs'])
            z=att.norm(h[:,T].reshape(-1,128),buf['gates'][j].reshape(-1,128))
            chunks.append(z.reshape(B,32,128)[:min(B,128*n-first)])
        core=torch.cat(chunks).reshape(128,n,32,128)
        check(core[[0,127]],head,('all head outputs',i))
        which=torch.eye(32,device='cuda',dtype=torch.bool)[:,None,:,None]
        y=torch.cat([core,torch.where(which,head[1],head[0]),torch.where(which,head[0],head[1])])
        outputs=[]
        width=B*self.W
        for start in range(0,n*len(y),width):
            ends=min(start+width,n*len(y))
            ids=torch.arange(start,ends,device='cuda')
            j=pad(ids%n,width)
            m=pad(y.flatten(0,1)[start:ends].flatten(-2),width).unflatten(0,(B,self.W))
            z=att.out_proj(m).flatten(0,1)
            r=inject(z,buf['skip'][j],buf['scale'][j]).unflatten(0,(B,self.W))
            outputs.append(local(layer,r).flatten(0,1)[:len(ids)].clone())
        results=torch.cat(outputs).reshape(len(y),n,-1)
        check(results[[0,127]].flatten(0,1),native,('whole endpoint',i))
        return results

    def compare(self,banks,kw):
        t=self.T
        x=banks[37].cuda()
        n=x.shape[1]
        change37=self.change(37,x,kw[37],x[0,:,t].contiguous())
        check(change37[0],banks[38][0,:,t].cuda(),'native keep 37')
        x=banks[38].cuda()
        p=self.change(38,x,kw[38],change37[0])
        q=self.change(38,x,kw[38],change37[127])
        check(p[0],banks[39][0,:,t].cuda(),'native keep 38')
        full=[]
        width=self.B*self.W
        case=torch.arange(n,device='cuda')
        for swap in (0,1):
            tray=[]
            for start in range(0,len(change37)*n,width):
                budget=change37.flatten(0,1)[start:start+width]
                j=torch.arange(start,start+len(budget),device='cuda')%n
                tray.append(self.regular(self.s.layers[38],x,kw[38],(budget,j,j*0,j*0+swap)))
            z=torch.cat(tray).reshape(len(LABELS),n,-1)
            check(p[127*swap],z[0],('with Keep 37',swap))
            check(q[127*swap],z[127],('with Reset 37',swap))
            full.append(z)
        del change37
        full.extend([p,q])
        last=self.s.layers[39]
        bank=banks[39].cuda()
        mask=[]
        def observe(m,args,out):
            v=bank.new_empty((1,1,self.W,1))
            mask.append(build_attention_mask_from_topk(last.self_attn.config,out,v,self.W))
        tests=torch.cat([z[[0,127]] for z in full]).flatten(0,1)
        j=case.repeat(8)[:self.B]
        tests=tests[:self.B]
        with hooks() as add:
            add(last.self_attn.indexer,observe)
            native=last(self.combine(bank,(tests,j,j*0,j*0)),**kw[39])[:len(j),t]
        layer=Final(last,bank,kw[39],t,mask[0],self.B)
        check(layer.run(tests,j,j*0,j*0),native,'native 39')
        reports=[]
        for z in full:
            parts=[]
            for start in range(0,len(z)*n,width):
                data=z.flatten(0,1)[start:start+width]
                j=torch.arange(start,start+len(data),device='cuda')%n
                parts.append(self.score(layer.run(data,j,j*0,j*0)))
            reports.append([torch.cat(r).reshape(len(z),n,*r[0].shape[1:]) for r in zip(*parts,strict=True)])
        y,s=[torch.stack(z).cpu() for z in zip(*reports,strict=True)]
        assert s.dtype==torch.bfloat16 and torch.isfinite(s).all()
        return dict(n=n//4,ids=encode(y.numpy(),'<i4'),scores=encode(s.view(torch.uint16).numpy(),'<u2'))

@torch.inference_mode()
def main(groups,tag,pilot=False):
    assert 2<=groups<=18 and groups%2==0
    torch.set_float32_matmul_precision('highest')
    meta,digest,ids,ref,logits=inputs(tag)
    scores=np.concatenate([q['scores'] for q in table_parts(tag)],1)
    s=Model('q4')
    set_prefix(s,PROMPTS[tag])
    test=Signals(s,meta,ids,scores,2)
    name='signals_q4_'+tag
    source=sha256()
    for f in ('signals','signal_plan','history','history_plan','reset','reset_plan','columns','columns_plan','plan'):
        source.update((ROOT/(f+'.py')).read_bytes())
    out=dict(meta=meta,tag=tag,digest=digest,groups=groups,rows=rows(),labels=LABELS,parts_order=PARTS,
             sites=SITES,previous=PREVIOUS)
    stage=Resume(name+('_pilot' if pilot else ''),dict(out,source=source.hexdigest()),['consensus','repeat'])
    out['parts']=[]
    for i in range(0,len(rows()),groups):
        part=list(range(i,min(len(rows()),i+groups)))
        def run():
            bank,kw=test.extract(part)
            print('captured',tag,i,len(part),time.ctime(),flush=True)
            return test.compare(bank,kw)
        out['parts'].append(run() if pilot else stage(i,run))
        print('signals',tag,i,len(rows()),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    file=DATA/(name+'.json.gz')
    tmp=file.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(out,allow_nan=False,separators=(',',':')).encode(),
                                  compresslevel=4,mtime=0))
    tmp.replace(file)

if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
