"""Controlled changes to the last recurrent layer following an expert swap."""
import hashlib,sys,time
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as backend

from rec_plan import SITE,N_HEADS,development_pairs,selection,controls,choose
from plan import ROOT,DATA,PROMPTS,pairs,table
from runtime import Model
from tower import Tower
from run import archive
from interchange import hooks
from batches import Resume

@contextmanager
def convolution(fn):
    base=backend.causal_conv1d_forward
    def apply(module,x,*a,**kw):
        return fn(base,module,x,a,kw)
    with patch.object(backend,'causal_conv1d_forward',apply):
        yield

class Delta(Tower):
    def capture(self):
        layer=self.s.layers[SITE]
        att=self.att=layer.linear_attn
        assert (att.num_v_heads,att.head_v_dim,att.key_dim)==(32,128,2048)
        store={}
        def keep(k,v):store.setdefault(k,[]).append(v.contiguous().clone())
        def save(k):
            def observe(m,a,y):
                keep(k,y[:,-2:])
            return observe
        def pre(m,a):
            v,z=a
            keep('core',v.reshape(self.bs,-1,N_HEADS,128)[:,-1])
            keep('gate',z.reshape(self.bs,-1,N_HEADS,128)[:,-1])
        def mixed(m,a,y):
            h,skip,scale=y
            keep('h',h[:,-2:])
            keep('inject',scale[:,-1])
        def see(base,m,x,a,kw):
            y=base(m,x,*a,**kw)
            if a[1]==SITE:
                keep('convolved',y[:,:,-2])
            return y
        with convolution(see),hooks()as add:
            add(self.s.layers[SITE-1],lambda m,a,y:keep('history',y))
            add(layer.attn_hyper_connection,mixed)
            add(att.in_proj_qkv,save('qkv'))
            add(att.in_proj_a,save('decay'))
            add(att.in_proj_b,save('write'))
            add(att.norm,pre,pre=True)
            add(att.out_proj,lambda m,a:keep('output',a[0][:,-1]),pre=True)
            add(att,save('raw'))
            super().capture()
        self.ref={k:torch.cat(v)[:len(self.facts)]for k,v in store.items()}
        assert len(self.ref['convolved'])==len(self.facts)
        print('reference',time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)

    def pad(self,t):
        pad=-len(t)%self.bs
        return torch.cat([t,t[:1].expand(pad,*t.shape[1:])])if pad else t

    def before(self,index):
        # Save just the last position of the post-M37 state. All other
        # positions agree exactly with the ordinary recipient.
        out=[]
        n=len(index)
        for off in range(0,n,self.window*self.bs):
            ids=self.pad(index[off:off+self.window*self.bs])
            a,b=ids.T
            x=self.edit(a,self.b['z'][b])
            for j in range(33,SITE):
                layer=self.s.layers[j]
                for order,z in enumerate(x.split(self.bs)):
                    f=layer.forward if order else layer
                    z.copy_(f(z,**self.kw[j]))
            assert torch.equal(x[:,:-1],self.ref['history'][a,:-1])
            out.append(x[:,-1].clone())
            print('prefix',off,n,time.ctime(),flush=True)
        return torch.cat(out)[:n]

    @contextmanager
    def control(self,a,b,plan):
        from rec_plan import CODES
        layer=self.s.layers[SITE]
        att=self.att
        ref=self.ref
        hold=plan.get('hold',0)
        source=plan.get('source','')
        mem=source in ('memory','both')
        lag=source in ('lag','both')
        direct=source in ('right','prompt')
        alter=mem or lag or direct
        def hyper(m,args,y):
            q,skip,g=y
            if direct:q[:,-2]=ref['h'][b,0]
            if source in ('equals','prompt'):q[:,-1]=ref['h'][b,1]
            if hold&CODES['inject']:g[:,-1]=ref['inject'][a]
            return q,skip,g
        def qkv(m,args,y):
            if lag or mem:y[:,-2]=ref['qkv'][b,0]
            for i,(lo,hi) in enumerate(((0,2048),(2048,4096),(4096,8192))):
                if hold&(1<<i):y[:,-1,lo:hi]=ref['qkv'][a,1,lo:hi]
            return y
        def scalar(k):
            def hook(m,args,y):
                if mem:y[:,-2]=ref[k][b,0]
                if hold&CODES[k]:y[:,-1]=ref[k][a,1]
                return y
            return hook
        def convolve(base,m,x,args,kw):
            assert args[1]==SITE
            y=base(m,x,*args,**kw)
            if lag and not mem:y[:,:,-2]=ref['convolved'][a]
            elif mem and not lag:
                # Recompute the last convolution, retaining the changed
                # activation at R only as a source for recurrent memory.
                v=x.clone()
                v[:,:,-2]=ref['qkv'][a,0]
                y[:,:,-1]=base(m,v,*args,**kw)[:,:,-1]
            return y
        def norm(m,args):
            raw,z=args
            def fix(x,k,heads):
                t=x.view(self.bs,-1,N_HEADS,128)
                t[:,-1,heads]=ref[k][a][:,heads]
            if hold&CODES['gate']:fix(z,'gate',slice(None))
            for k,x in [('core',raw),('gate',z)]:
                if k in plan:fix(x,k,plan[k])
            return raw,z
        def heads(m,args):
            x=args[0].clone()
            if 'heads'in plan:
                hs=plan['heads']
                x.unflatten(-1,(32,128))[:,-1,hs]=ref['output'][a].unflatten(-1,(32,128))[:,hs]
            if hold&CODES['output']==CODES['output']or len(plan.get('heads',[]))==32:
                assert torch.equal(x[:,-1],ref['output'][a])
            return (x,)
        def update(m,args,y):
            if alter:y[:,-2]=ref['raw'][a,0]
            return y
        with hooks()as add:
            if direct or source in ('equals','prompt')or hold&CODES['inject']:
                add(layer.attn_hyper_connection,hyper)
            if lag or mem or hold&7:add(att.in_proj_qkv,qkv)
            if mem or hold&CODES['decay']:add(att.in_proj_a,scalar('decay'))
            if mem or hold&CODES['write']:add(att.in_proj_b,scalar('write'))
            if hold&CODES['gate']or 'gate'in plan or 'core'in plan:add(att.norm,norm,pre=True)
            if 'heads'in plan or hold&CODES['output']==CODES['output']:add(att.out_proj,heads,pre=True)
            if alter:add(att,update)
            if mem or lag:
                with convolution(convolve):yield
            else:yield

    def forward(self,indices,after,plan):
        B=self.bs
        n=len(indices)
        ids=self.pad(indices)
        a=ids[:,0]
        y=self.ref['history'][a]
        if not plan.get('base',False):
            y[:,-1]=self.pad(after)
        for j in (SITE,SITE+1):
            layer=self.s.layers[j]
            for i,t in enumerate(y.split(B)):
                f=layer.forward if i else layer
                if j==SITE:
                    src,target=ids[i*B:(i+1)*B].T
                    with self.control(src,target,plan):
                        t.copy_(f(t,**self.kw[j]))
                else:t.copy_(f(t,**self.kw[j]))
        pred=[self.score(self.s.m.model.hyper_connection_mixer(z))for z in y.split(B)]
        return [torch.cat(x)[:n].tolist()for x in zip(*pred)]

    def test(self,index,plans,stage):
        ix=torch.as_tensor(index,device='cuda')
        state=self.before(ix)
        calls={}
        for name,plan in plans.items():
            ids=[]
            scores=[]
            for j in range(0,len(index),self.bs*self.window):
                run=lambda:self.forward(ix[j:j+self.bs*self.window],state[j:j+self.bs*self.window],plan)
                a,b=stage(name+'_'+str(j),run)
                ids.extend(a)
                scores.extend(b)
            calls[name]=(ids,scores)
            print('run',name,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return {k:{tag:v[j]for tag,v in calls.items()}for j,k in enumerate(('ids','scores'))}

def identities(resp,prior,rows):
    for k in ('ids','scores'):
        data=resp[k]
        before=prior['freeze'][k]
        for a,b in [('same','same'),('full','full'),('frozen','without_A38')]:
            assert np.array_equal(data[a],np.asarray(before[b])[rows]),(k,a,b)
        for a,b in [('heads','hold_output'),('allgate','hold_gate'),('allcore','hold_core'),
                    ('native_both','native_right'),('swap_both','swap_right')]:
            assert np.array_equal(data[a],data[b]),(k,a,b)

@torch.inference_mode()
def main(bs,window,key):
    import tower
    pilot=key=='pilot'
    mode='original'if pilot else key
    s=Model('q4')
    prior=table('path_'+mode)
    dev=development_pairs()
    ix=pairs()
    if pilot:
        mini=tower.grid()[:2*bs]
        tower.grid=lambda:mini
        dev=dev[np.max(dev,axis=1)<len(mini)][:bs]
        rows=np.flatnonzero(np.max(ix,axis=1)<len(mini))[:bs]
        ix=ix[rows]
        assert len(dev)and len(ix)
    else:rows=np.arange(len(ix))
    runner=Delta(s,bs,PROMPTS[mode],window)
    assert runner.s.meta()==prior['meta']
    if not pilot:assert runner.obs==table(mode)['obs']
    code=hashlib.sha256()
    for q in ('tower','recurrent','rec_plan','plan','run'):code.update((ROOT/(q+'.py')).read_bytes())
    header=dict(index=ix.tolist(),meta=s.meta(),bs=bs,window=window,source=mode)
    def evaluate(phase,index,plans):
        stage=Resume('delta_'+key+'_'+phase,dict(header,sha=code.hexdigest(),plans=plans),
                         ['consensus','repeat','matched'])
        return runner.test(index,plans,stage)
    out=dict(header)
    if key=='original':
        dev_ans=evaluate('dev',dev,selection())
        rank=choose(dev,dev_ans,s.meta(),runner.obs['native'])
        out.update(development=dev.tolist(),dev=dev_ans)
    elif pilot:rank=dict(order=list(range(N_HEADS)))
    else:rank=table('delta_original')['rank']
    plans=controls(rank['order'])
    if pilot:
        keep=['same','full','frozen','hold_output','hold_gate','hold_core','heads','allgate','allcore',
              'z1','core2','hold4','only8','hold_value','only_gate','hold_query']
        plans={k:v for k,v in plans.items()if k in keep or 'source'in v}
    result=evaluate('test',ix,plans)
    identities(result,prior,rows)
    if not pilot:
        out.update(rank=rank,plans=plans,test=result)
        archive('delta_'+mode,out)
    else:print('pilot passed',flush=True)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
