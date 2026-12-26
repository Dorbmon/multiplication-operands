"""A single-neuron update and sixteen downstream responses on the tens query."""
import gzip, json, time, hashlib
import numpy as np
import torch
from depth import Model,codebook,Diagnostic,NEW,archive,metadata,Resume,chunks,centers,compress
from intervene import Batch
from plan import DATA,ROOT,Fit,DIM
from receiver_plan import rows
from mix_plan import FRESH,TRAIN,decode,summary
from short_plan import SOURCES,ARMS,NATIVE,PATCH

def gpu(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda')

def neuron(s,b,channel,code=None,heads=(7,8),value=None,capture=False,steps=4):
    data={}
    def config(t,add):
        if code is not None and t.i>0:t.value_edge(add,code,heads=heads)
        if t.i!=1:return
        def activation(m,a):
            x=a[0]
            data['z']=x[:,0,channel].float().clone()
            if value is not None:
                clone=x.clone()
                clone[:,0,channel]=value.to(x.dtype)
                return (clone,)
        add(s.layers[22].mlp.down_proj,activation,pre=True)
        if capture:
            def take(m,a,j):data[j]=a[0][:,0].float().clone()
            for j in (22,23):
                add(s.layers[j].post_attention_layernorm,lambda m,a,j=j:take(m,a,j),pre=True)
            def att(m,a,z):data['attention']=z[:,0].float().clone()
            add(s.layers[22].self_attn.o_proj,att)
    y,z=b.run(config,steps=steps,log=True)
    data['ids']=y.tolist()
    data['logits']=z[:,1].tolist()
    return data

def ordinary(s,ps,channel,stats=None):
    b=Batch(s,ps)
    run=lambda z:neuron(s,b,channel,value=z)
    clean=run(None)
    value=clean['z']
    out=dict(ids=dict(base=clean['ids']),logits=dict(base=clean['logits']),z=value.tolist())
    if stats is None:return out
    h=np.array(clean['ids'])[:,0]-15
    h=np.where((h>=1)&(h<=9),h,0)
    mean=gpu(np.asarray(stats['means'])[h])
    shift=stats['std']
    changes=dict(same=value,mean=torch.full_like(value,stats['mean']),conditional=mean,
                 flip=mean*2-value,zero=torch.zeros_like(value),up=value+shift,down=value-shift)
    for k,v in changes.items():
        r=run(v)
        out['ids'][k]=r['ids']
        out['logits'][k]=r['logits']
    assert out['ids']['base']==out['ids']['same'] and set(out['ids'])==set(NATIVE)
    return out

class Small:
    """Re-evaluate specified channels using the layer's actual weights."""
    def __init__(self,s,j,indices):
        l=s.layers[j]
        gamma=l.post_attention_layernorm.weight.float()[None,:]
        self.eps=l.post_attention_layernorm.variance_epsilon
        self.g=l.mlp.gate_proj.weight[indices].float()*gamma
        self.u=l.mlp.up_proj.weight[indices].float()*gamma
        self.v=l.mlp.down_proj.weight[:,indices].float()
    def phase(self,r):
        norm=(r.square().mean(1,keepdim=True)+self.eps).rsqrt()
        u=norm*(r@self.u.T)
        g=torch.nn.functional.silu(norm*(r@self.g.T))
        return u,g,norm
    def change(self,r,x):
        u,g,t=self.phase(r)
        a,b,_=self.phase(r+x)
        linear=g*t*(x@self.u.T)
        returns=dict(full=b*a-g*u,gate=(b-g)*u,up=g*(a-u),linear=linear)
        return {name:z@self.v.T for name,z in returns.items()},returns

class Local(Diagnostic):
    def prepare(self,plan,alphabet):
        self.basis()
        self.j=plan['22']['top'][0]
        self.first=Small(self.s,22,[self.j])
        self.last=Small(self.s,23,plan['23']['top'][:16])
        self.chars=alphabet
        self.baseline=neuron(self.s,self.source,self.j,self.code,capture=True)
        self.out=dict(clean=self.clean.tolist(),ids={},logits={},scalar={},calc={})
        self.save('right',self.baseline)
    def save(self,name,res):
        self.out['ids'][name]=res['ids']
        self.out['logits'][name]=res['logits']
    def readout(self,shift):
        def setup(b,add):
            if b.i>0:b.value_edge(add,self.code)
            if b.i!=1:return
            def edit(m,args):
                h=args[0]
                return ((h.float()+shift[:,None,:]).to(h.dtype),)
            add(self.s.m.model.norm,edit,pre=True)
        y,z=self.source.run(setup,steps=4,log=True)
        return dict(ids=y.tolist(),logits=z[:,1].tolist())
    def change(self,name):
        if name in ('four','mean','reverse'):
            y=compress(self.chars,self.coef,2)
            if name=='mean':y*=0
            elif name=='reverse':y*=-1
        elif name=='actual_change':
            n,b,d=np.array(self.rows).T
            y=self.amplitude(self.old-self.mu)[:,0]+n*(d-b)
        elif name=='full':y=self.coef
        else:
            raw=self.graph_shift('only20')if name=='only20'else self.graph_shift(drop=int(name[2:]))
            y=compress(self.chars,self.amplitude(self.old+raw-self.mu)[:,0],2)
        return self.mu+y[:,None]*self.beta-self.old
    def attention(self,delta,mode='exact'):
        observed={}
        def config(b,add):
            if b.i!=1:return
            b.value_edge(add,self.code)
            self.inputs(b,add,mode,gpu(delta),False)
            def take(m,a,h):
                observed['x']=h[:,0].float()-self.baseline['attention']
            add(self.s.layers[22].self_attn.o_proj,take)
            def measure(m,a):
                observed['z']=a[0][:,0,self.j].float().clone()
            add(self.s.layers[22].mlp.down_proj,measure,pre=True)
        self.source.run(config,steps=2)
        return observed
    def paths(self,x,all_arms):
        y,my=self.first.change(self.baseline[22],x)
        Y=y['full']
        def rec(d):return self.last.change(self.baseline[23],d)[0]
        m=rec(x+Y)
        Z=m['full']
        if not all_arms:return x+Y+Z
        X=x
        alt={}
        for name in ('gate','up','linear'):
            v=X+y[name]
            alt[name]=v+rec(v)['full']
        z_x=rec(x)['full']
        z_y=rec(Y)['full']
        step=X+y['up']
        linear=X+y['linear']
        arms=dict(X=X,Y=Y,Z=Z,XY=X+Y,XZ=X+Z,YZ=Y+Z,XYZ=X+Y+Z,
                  to_X=X+Y+z_x,to_Y=X+Y+z_y,direct=X+z_x,serial=Y+z_y,serial_Z=z_y,
                  step=step+rec(step)['gate'],up=alt['up'],gate=alt['gate'],
                  other_up=X+Y+m['up'],other_gate=X+Y+m['gate'],simple=linear+rec(linear)['gate'],
                  linearized=alt['linear'],negative=-(X+Y+Z),norm=Y-y['linear']+X+rec(Y-y['linear']+X)['full'],
                  nil=torch.zeros_like(X))
        assert set(arms)==set(ARMS)
        self.out['calc']={m:v[:,0].tolist()for m,v in my.items()}
        return arms
    def execute(self):
        self.coef=self.amplitude(self.old+self.graph_shift()-self.mu)[:,0]
        for name in SOURCES:
            a=self.attention(self.change(name))
            self.out['scalar'][name]=a['z'].tolist()
            shifts=self.paths(a['x'],name=='four')
            if name=='four':
                for arm,v in shifts.items():self.save(arm,self.readout(v))
            else:self.save('src_'+name,self.readout(shifts))
        for mode in ('key','value'):
            a=self.attention(self.change('four'),mode)
            self.save('src_'+mode,self.readout(self.paths(a['x'],False)))
        assert self.out['ids']['nil']==self.baseline['ids']
        # Target z enters only the following explicitly labelled controls.
        source=neuron(self.s,self.source,self.j)
        assert source['ids']==self.out['clean']
        alternate=Batch(self.s,[(n,d)for n,b,d in self.rows])
        target=neuron(self.s,alternate,self.j)
        self.out['target']=target['ids']
        self.out['scalar'].update(old=source['z'].tolist(),right=self.baseline['z'].tolist(),oracle=target['z'].tolist())
        p,q,r=(self.baseline['z'],source['z'],target['z'])
        for name in PATCH:
            h={'h7':(7,),'h8':(8,)}.get(name,(7,8))
            code=None if name in ('only','same')else self.code
            z={'same':q,'right':p,'mirror':2*p-r,'static':q,'reset':gpu(self.out['scalar']['four'])}.get(name,r)
            y=neuron(self.s,self.source,self.j,code,h,value=z)
            self.save('patch_'+name,y)
        assert self.out['ids']['patch_same']==source['ids']
        assert self.out['ids']['patch_right']==self.baseline['ids']
        return self.out

@torch.inference_mode()
def main():
    from short_plan import fit_stats
    s=Model()
    book=codebook(s)
    a=DATA/'original.json.gz'
    b=DATA/'mix.json.gz'
    mix=json.load(gzip.open(b))
    plan=summary(mix['design'])
    j=plan['22']['top'][0]
    q=json.load(gzip.open(a))
    raw=decode(q['training'],215,DIM)
    fit=Fit(TRAIN,raw)
    alphabet=centers(raw)
    dev=[ordinary(s,ps,j)for ps in chunks(TRAIN,100)]
    stats=fit_stats(dev)
    w=mix['design']
    impact=decode(w['weights']['22'],10,4864)[:,j]
    base=dict(meta=metadata(),bs=100,train=TRAIN,dev=dev,stats=stats,read=impact.tolist(),first=j,
             second=plan['23']['top'][:16])
    out=dict(base,results={})
    digest=hashlib.sha256(a.read_bytes())
    digest.update(b.read_bytes())
    for name in ['short','short_plan','mix_plan','depth','receiver','intervene','plan','receiver_plan','alphabet']:
        digest.update((ROOT/(name+'.py')).read_bytes())
    for tag,prefix in [('original',None),('new',NEW),('fresh',FRESH)]:
        if prefix:
            del s
            s=Model(prefix)
        for mode in ('native','test'):
            key=tag+'_'+mode
            section=out['results'][key]=dict(rows=rows(mode),prefix=s.prefix,groups=[])
            resume=Resume('coord_short_'+key,dict(base,sha=digest.hexdigest(),section=section),[])
            for i,ps in enumerate(chunks(section['rows'],100)):
                def run():
                    if mode=='native':return ordinary(s,ps,j,stats)
                    local=Local(s,fit,ps,book,q['edges'])
                    local.prepare(plan,alphabet)
                    return local.execute()
                section['groups'].append(resume(i,run))
                print(tag,mode,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'short.json.gz',out)

if __name__=='__main__':main()
