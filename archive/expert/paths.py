"""Freeze individual responses in the final seven blocks after one routed expert changes."""
import sys,time,hashlib,json
import numpy as np
import torch
from plan import EXPERT,ROOT,PROMPTS,DEV,grid,pairs,table,unpack
from path_plan import NAMES,responses,project,pieces
from profile_read import profile
from plan import development
from run import archive
from runtime import Model
from tower import Tower
from interchange import hooks
from batches import Resume

class Readout(Tower):
    def capture(self):
        storage={}
        def keep(k,t):
            storage.setdefault(k,[]).append(t[:,-1].contiguous().clone())
        def vector(k):
            def post(m,a,y):
                value,_,scale=y
                keep(k,value)
                keep(k+'gate',scale)
            return post
        def output(k):
            def post(m,a,y):
                keep(k+'raw',y[0]if isinstance(y,tuple)else y)
            return post
        with hooks() as add:
            for j in self.suffix:
                for k,pre,post in self.sites(j):
                    add(pre,vector(k))
                    add(post,output(k))
            mixer=self.s.m.model.hyper_connection_mixer
            add(mixer,lambda m,a,y:keep('final',a[0]))
            add(mixer.input_mix_weight_up,lambda m,a,y:keep('factor',y))
            super().capture()
        self.ref={k:torch.cat(v)[:len(self.facts)]for k,v in storage.items()}
        print('with references',torch.cuda.max_memory_allocated()/2**30,flush=True)
    def sites(self,j):
        layer=self.s.layers[j]
        attn=layer.linear_attn if layer.layer_type=='linear_attention'else layer.self_attn
        return [('A'+str(j),layer.attn_hyper_connection,attn),('M'+str(j),layer.mlp_hyper_connection,layer.mlp)]
    def direct(self):
        # Conditional linear map assuming the residual RMS factors and final
        # sigmoid weights remain at their ordinary values. Use float32 here.
        g=self.s.m.model.hyper_connection_mixer
        mul=self.ref['factor'].sigmoid().float()
        norm=g.hc_norm
        z=self.ref['final'].float().unflatten(-1,(g.hc_count,g.hidden_size))
        gain=torch.rsqrt(z.square().mean(-1,keepdim=True)+norm.eps)
        weight=1+norm.weight.float().view(g.hc_count,g.hidden_size)
        scale=self.b['coefficient'].float()
        y=mul.view_as(z)*gain*weight
        # Verify all ten logits by rebuilding the actual bfloat16 operation.
        exact=(((z*gain*weight).bfloat16()*mul.view_as(z).bfloat16()).mean(1))
        for i in range(0,len(exact),self.bs):
            row=exact[i:i+self.bs]
            batch=torch.cat([row,row[:1].expand(self.bs-len(row),-1)])
            ids,scores=self.score(batch[:,None])
            assert torch.equal(scores[:len(row)],self.b['digits'][i:i+self.bs])
            assert torch.equal(ids[:len(row)],self.b['native'][i:i+self.bs])
        coeff=((self.b['index']==EXPERT)*self.b['weight']).float().sum(1)
        y=(y*scale[:,:,None]).mean(1)*coeff[:,None]
        u=self.s.m.lm_head.weight[self.s.digits].float()
        u=u-u.mean(0)
        a=(u[None,:,:]*y[:,None,:])@self.down.float()
        a=a-a.mean(1,keepdim=True)
        return a.cpu().numpy().astype(float)
    def pass_through(self,x,ids,enabled):
        # At E restore the signal entering the respective submodule plus
        # its injection gates, preserving the present residual skip.
        def clamp(k,frozen,source):
            def intervene(m,a,data):
                value,skip,gate=data
                value[:,-1]=torch.where(frozen,self.ref[k][source],value[:,-1])
                gate[:,-1]=torch.where(frozen,self.ref[k+'gate'][source],gate[:,-1])
                return value,skip,gate
            return intervene
        def verify(k,frozen,source):
            def post(m,a,y):
                raw=(y[0]if isinstance(y,tuple)else y)[:,-1]
                assert torch.equal(raw[frozen[:,0]],self.ref[k+'raw'][source][frozen[:,0]])
            return post
        bs=self.bs
        for j in self.suffix:
            layer=self.s.layers[j]
            for w,t in enumerate(x.split(bs)):
                source=ids[w*bs:(w+1)*bs]
                with hooks()as add:
                    for k,pre,post in self.sites(j):
                        frozen=~enabled[w*bs:(w+1)*bs,NAMES.index(k),None]
                        add(pre,clamp(k,frozen,source))
                        add(post,verify(k,frozen,source))
                    fn=layer if w==0 else layer.forward
                    out=fn(t,**self.kw[j])
                    t.copy_(out)
                    del out
        return x
    def predict(self,x):
        # Use full sequence shapes even when only E has changed.
        result=[self.score(self.s.m.model.hyper_connection_mixer(q))for q in x.split(self.bs)]
        return [torch.cat(v)for v in zip(*result)]
    def roles(self,index,progress=None,pilot=False):
        active,names=responses()
        if pilot:
            active=active[:6]
            names=names[:6]
        n=len(index)
        B=self.bs
        header=np.tile(index,(len(names),1))
        choices=np.repeat(active,n,axis=0)
        header[:n,1]=header[:n,0]
        def compute(start,stop):
            t=header[start:stop]
            d=choices[start:stop]
            if len(t)%B:
                size=B-len(t)%B
                t=np.concatenate([t,np.repeat(t[:1],size,axis=0)])
                d=np.concatenate([d,np.repeat(d[:1],size,axis=0)])
            i,j=torch.as_tensor(t,device='cuda').T
            change=self.edit(i,self.b['z'][j])
            signal=change[:,-1].float()-self.b['state'][i,-1].float()
            final=self.pass_through(change,i,torch.as_tensor(d,device='cuda'))
            token,scores=self.predict(final)
            control=i==j
            assert torch.equal(final[control,-1],self.ref['final'][i[control]])
            assert torch.equal(token[control],self.b['native'][i[control]])
            assert torch.equal(scores[control],self.b['digits'][i[control]])
            N=stop-start
            res={'ids':token[:N].tolist(),'scores':scores[:N].tolist()}
            # Record the two final-only controls on the full arm.
            if start<2*n and stop>n:
                lo=max(n-start,0)
                hi=min(2*n-start,N)
                ref=self.ref['final'][i]
                direct=(ref.float()+signal).bfloat16()
                remainder=(final[:,-1].float()-signal).bfloat16()
                for label,val in [('direct',direct),('indirect',remainder)]:
                    final[:,-1]=val
                    ids,logits=self.predict(final)
                    res[label]=(ids[lo:hi].tolist(),logits[lo:hi].tolist())
            return res
        parts=[]
        for j in range(0,len(header),self.window*B):
            end=min(j+self.window*B,len(header))
            run=lambda:compute(j,end)
            v=run()if progress is None else progress(j,run)
            parts.append(v)
            print('responses',j,end,len(header),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        out={}
        for q,what in enumerate(('ids','scores')):
            a=np.concatenate([p[what]for p in parts])
            data=dict(zip(names,a.reshape(len(names),n,*a.shape[1:]).tolist()))
            for k in ('direct','indirect'):
                z=np.concatenate([p[k][q]for p in parts if k in p])
                assert len(z)==n
                data[k]=z.tolist()
            out[what]=data
        return out

@torch.inference_mode()
def main(bs=80,window=12,mode='original'):
    assert mode in ['pilot',*PROMPTS]
    torch.set_float32_matmul_precision('highest')
    pilot=mode=='pilot'
    k='original' if pilot else mode
    s=Model('q4')
    p=np.asarray(grid()).prod(1)
    if pilot:
        import tower
        tower.grid=lambda:grid()[:bs]
    engine=Readout(s,bs,PROMPTS[k],window)
    maps=engine.direct()
    if pilot:
        print(maps.shape,flush=True)
        arr=np.random.default_rng(50).integers(0,bs,size=(2*bs+10,2))
        m=engine.roles(arr,pilot=True)
        z=engine.array('z')
        ex=profile(engine,arr[:,0],dict(same=z[arr[:,0]],full=z[arr[:,1]]))
        for q in ['scores','ids']:
            assert np.array_equal(np.array(ex[q]['full'])[:,0],m[q]['frozen'])
            assert np.array_equal(np.array(ex[q]['full'])[:,-1],m[q]['full'])
        print('pilot passed')
        return
    prior=table(k)
    assert prior['obs']==engine.obs and prior['meta']==s.meta()
    dev=np.isin(np.asarray(grid())[:,0]//10,list(DEV))
    mean=maps[dev].mean(0)if k=='original'else np.array(table('path_original')['map'])
    z=unpack(engine.obs['z'])
    index=pairs()
    i,j=index.T
    local=np.einsum('ijk,ik->ij',maps[i],z[j]-z[i])
    hdr=dict(bs=bs,window=window,meta=s.meta(),source=k,sites=NAMES,
             map=mean.tolist(),direct_prediction=local.tolist(),n_dev=int(dev.sum()))
    code=hashlib.sha256()
    for name in ['path_plan','paths','profile_read','plan','decompose','tower','run']:code.update((ROOT/(name+'.py')).read_bytes())
    code.update(json.dumps(engine.obs,sort_keys=True).encode())
    def progress(task):
        return Resume('paths_'+k+'_'+task,dict(hdr,sha=code.hexdigest()),['consensus','repeat','matched'])
    masks=engine.roles(index,progress('freeze'))
    edits=engine.answer(i,project(z,p,index,mean),progress('projection'))
    for m in (masks,edits):
        for q in ('ids','scores'):
            for t in ('same','full'):
                assert m[q][t]==prior['pairs'][q][t],(q,t)
    lead=development(unpack(table('original')['obs']['z']))['axes']['leading']
    trial=profile(engine,i,pieces(z,index,lead),progress('profile'))
    for q in ('scores','ids'):
        for name in ('same','full','leading','remove'):
            assert np.array_equal(np.asarray(trial[q][name])[:,-1],prior['pairs'][q][name])
        assert np.array_equal(np.asarray(trial[q]['full'])[:,0],masks[q]['frozen'])
    archive('path_'+k,dict(hdr,freeze=masks,proj=edits,profile=trial))
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
