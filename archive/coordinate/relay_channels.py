"""From the changed right value to the four messages, one gated channel at a time."""
import time,hashlib,json,gzip
from pathlib import Path
import numpy as np
import torch
from plan import ROOT,DATA,Fit,DIM
from mix_plan import WIDTH,SEEDS,TRAIN,FRESH,summary,decode
from short import Model,Local,codebook,archive,metadata,chunks,Resume,gpu,centers,NEW
from receiver_plan import rows
from relay_plan import LAYERS,SIZES,MODES,EDGE_MODES,selection,choices
from mix import Test

def cat(data,names):
    return {k:np.concatenate([x[k]for x in data])for k in names}

class Layer:
    def __init__(self,layer):
        z=layer.post_attention_layernorm
        self.eps=z.variance_epsilon
        self.u=layer.mlp.up_proj.weight.detach().float()*z.weight.detach().float()
        self.g=layer.mlp.gate_proj.weight.detach().float()*z.weight.detach().float()
        self.v=layer.mlp.down_proj.weight.detach().float()
    def parts(self,x):
        norm=(x.square().mean(1,keepdim=True)+self.eps).rsqrt()
        u=norm*(x@self.u.T)
        g=torch.nn.functional.silu(norm*(x@self.g.T))
        return u,g
    def channel(self,x):
        u,g=self.parts(x)
        return u*g

class Parameters:
    @torch.no_grad()
    def __init__(self,s):
        self.layers={j:Layer(s.layers[j])for j in LAYERS}
        att=s.layers[22].self_attn
        norm=s.layers[22].input_layernorm
        self.W=torch.cat([att.k_proj.weight,att.v_proj.weight[:64]],0).float()*norm.weight.float()
        self.bias=torch.cat([att.k_proj.bias,att.v_proj.bias[:64]],0).float()
        self.eps=norm.variance_epsilon
        self.heads=[s.layers[16].self_attn.o_proj.weight[:,64*h:64*(h+1)].float() for h in (7,8)]
        read=s.m.lm_head.weight[15:25].float()*s.m.model.norm.weight.float()
        self.Q=torch.linalg.qr((read[1:]-read[:1]).T,mode='reduced').Q
        assert self.W.shape==(192,896)and self.Q.shape==(896,9)
        order=json.load(gzip.open(ROOT.parent/'circuit/data/ranking.json.gz'))['groups']['top']
        self.leading=gpu(np.isin(np.arange(WIDTH),order))

class Graph:
    @torch.no_grad()
    def __init__(self,trial,params):
        self.p=params
        self.edges=trial.edges
        self.n=trial.n
        self.r={j:trial.b[j].float() for j in LAYERS}
        self.x={j:params.layers[j].channel(self.r[j])for j in LAYERS}
        self.input=trial.b['E22'].float()
        ray=trial.beta/trial.fit.scale**2
        c=gpu(ray/np.sum(ray*trial.beta,axis=1,keepdims=True))
        self.axis=c@params.W
        self.center=((gpu(trial.mu)-params.bias)*c).sum(1)
        z=trial.code[:,1]-trial.b['v16'][:,1].float()
        self.heads={h:(trial.b['alpha'][:,h-7,None]*z)@params.heads[h-7].T for h in (7,8)}
        self.base=self.read(self.input)
    def read(self,x):
        return (x*self.axis).sum(1)*(x.square().mean(1)+self.p.eps).rsqrt()-self.center
    def score(self,masks=None,mode='full',observe=None):
        out=dict(self.heads)
        for i,j in enumerate(LAYERS):
            layer=self.p.layers[j]
            terms=[z for k,z in out.items()if [k,j]in self.edges and not
                  (mode=='omit2021' and j==21 and k==20) and not
                  (mode=='through20'and j==21 and k!=20)]
            y=self.r[j]+sum(terms)
            v=layer.channel(y)-self.x[j]
            if mode=='gate'+str(j) or mode=='up'+str(j):
                u,g=layer.parts(self.r[j])
                a,b=layer.parts(y)
                v=(a-u)*g if mode=='up'+str(j)else u*(b-g)
            if j==20 and mode in ('leading20','omit_leading20'):
                v=v*(self.p.leading if mode=='leading20'else 1-self.p.leading)
            if observe is not None:observe.append(v)
            if masks is not None:v=v*masks[i]
            d=v@layer.v.T
            if mode=='hidden'+str(j) or mode=='visible'+str(j):
                visible=(d@self.p.Q)@self.p.Q.T
                d=visible if mode=='visible'+str(j) else d-visible
            out[j]=torch.zeros_like(d)if mode=='direct'+str(j)else d
            if mode=='direct'+str(j):retained=d
        if mode=='none':return self.base
        if mode.startswith('direct'):out[int(mode[-2:])]=retained
        if mode.startswith('skip'):out.pop(int(mode[-2:]))
        if mode=='only2021':return self.read(self.input+out[20]+out[21])
        if mode in ('only20','only21'):return self.read(self.input+out[int(mode[-2:])])
        if mode=='through20':return self.read(self.input+out[21])
        if mode=='except20':out.pop(20)
        return self.read(self.input+sum(out.values()))
    def integral(self):
        shape=(len(LAYERS),self.n,WIDTH)
        x,w=np.polynomial.legendre.leggauss(16)
        total=torch.zeros(shape,device='cuda',dtype=torch.float64)
        for a,b in zip((x+1)/2,w/2):
            z=torch.full(shape,float(a),dtype=torch.float32,device='cuda',requires_grad=True)
            r=self.score(z)
            g,=torch.autograd.grad(r.sum(),z)
            total+=g.double()*b
        observed=[]
        full=self.score(observe=observed).double()
        start=self.score(torch.zeros(shape,dtype=torch.float32,device='cuda')).double()
        error=(full-start)-total.sum((0,2))
        norm=torch.stack([v.double()*self.p.layers[j].v.norm(dim=0).double()for j,v in zip(LAYERS,observed)])
        return dict(gradient=total.square().sum(1).cpu().numpy(),
                    change=norm.square().sum(1).cpu().numpy(),
                    start=start.tolist(),full=full.tolist(),error=error.tolist())

def get(s,fit,examples,book,q):
    with torch.no_grad():
        return Local(s,fit,examples,book,q['edges'])

def table_lookup(loc,plan,alphabet):
    # Each possible message gives a cached result independent of the
    # algorithm choosing the message. No alternative prompt is run.
    loc.prepare(plan,alphabet)
    loc.coef=loc.amplitude(loc.old+loc.graph_shift()-loc.mu)[:,0]
    values=alphabet['2']['size']
    choices=[-values[1],-values[0],values[0],values[1]]
    answer=dict(full=[],small=[])
    for constant in choices:
        delta=loc.mu+constant*loc.beta-loc.old
        a=loc.attention(delta)
        x=loc.paths(a['x'],False)
        answer['small'].append(loc.readout(x)['ids'])
        norm={}
        Test.respond(loc,delta,record=norm)
        answer['full'].append(norm['ids'])
    return dict(choices=choices,ids=answer,bfloat=loc.coef.tolist(),
                right=loc.baseline['ids'],clean=loc.clean.tolist())

@torch.no_grad()
def evaluate(loc,params,masks):
    g=Graph(loc,params)
    y={k:g.score(gpu(m)[:,None,:])for k,m in masks.items()}
    for mode in EDGE_MODES:y[mode]=g.score(mode=mode)
    for j in (20,21):
        for name in MODES:y[name+str(j)]=g.score(mode=name+str(j))
    y['start']=g.base
    y['bf16']=gpu(loc.amplitude(loc.old+loc.graph_shift()-loc.mu)[:,0])
    y['bf16_start']=gpu(loc.amplitude(loc.old-loc.mu)[:,0])
    for a,b in [('start','bf16_start'),('full','bf16')]:
        assert torch.isfinite(y[a]).all() and (y[a]-y[b]).abs().max()<4., (a,(y[a]-y[b]).abs().max())
    return {k:z.tolist()for k,z in y.items()}

def discover(s,params,fit,book,q):
    data=[]
    for group in chunks(rows('dev'),100):
        a=get(s,fit,group,book,q)
        study=Graph(a,params)
        z=study.integral()
        data.append(z)
    n=len(rows('dev'))
    norms={name:np.sqrt(sum(o[name]for o in data)/n).tolist()for name in ('change','gradient')}
    out=dict(norms=norms,integrals={name:np.concatenate([o[name]for o in data]).tolist()for name in ['full','start','error']})
    tests=choices(norms,1)
    selected={k:m for k,m in tests.items()if k.startswith('keep')or k=='full'}
    p=[]
    for group in chunks(rows('dev'),100):
        loc=get(s,fit,group,book,q)
        p.append(evaluate(loc,params,selected))
    u=cat(p,p[0])
    base=np.linalg.norm(u['full']-u['start'])
    err=[float(np.linalg.norm(u['keep'+str(n)]-u['full'])/base) for n in SIZES]
    width=selection(err)
    out.update(width=width,error=err,predictions={k:v.tolist()for k,v in u.items()})
    return out

def main():
    a=DATA/'original.json.gz'
    b=DATA/'mix.json.gz'
    q=json.load(gzip.open(a))
    raw=decode(q['training'],215,DIM)
    fit=Fit(TRAIN,raw)
    alphabet=centers(raw)
    mix=json.load(gzip.open(b))
    plan=summary(mix['design'])
    s=Model()
    s.m.requires_grad_(False)
    book=codebook(s)
    params=Parameters(s)
    digest=hashlib.sha256(a.read_bytes())
    digest.update(b.read_bytes())
    for name in ['relay_plan','relay_channels','short','short_plan','mix','mix_plan','depth',
                 'receiver','receiver_plan','intervene','plan','alphabet']:
        digest.update((ROOT/(name+'.py')).read_bytes())
    base=dict(meta=metadata(),dev=rows('dev'),test=rows('test'),bs=100)
    sha=digest.hexdigest()
    saved=Resume('coord_channel_rank',dict(base,sha=sha),[])
    d=saved('discover',lambda:discover(s,params,fit,book,q))
    print('width',d['width'],d['error'],time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    masks=choices(d['norms'],d['width'])
    obj=dict(base,design=d,panels={})
    for tag,prefix in [('original',None),('new',NEW),('fresh',FRESH)]:
        if prefix:
            del s
            s=Model(prefix)
            s.m.requires_grad_(False)
        data=obj['panels'][tag]=dict(prefix=s.prefix,parts=[])
        saved=Resume('coord_channel_'+tag,dict(base,sha=sha,prefix=s.prefix,ranking=d),[])
        for i,ps in enumerate(chunks(rows('test'),100)):
            @torch.no_grad()
            def measure():
                loc=get(s,fit,ps,book,q)
                out=table_lookup(loc,plan,alphabet)
                out['values']=evaluate(loc,params,masks)
                return out
            data['parts'].append(saved(i,measure))
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'relay_channels.json.gz',obj)
if __name__=='__main__':main()
