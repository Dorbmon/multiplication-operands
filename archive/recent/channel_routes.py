"""Route one multiplier read to different MLP channels in two copies of a shared residual."""
import base64
import copy
from functools import partial
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from runtime import Model,archive
from interchange import hooks
from batches import Resume
from channel_plan import (SITES,PROMPTS,FIELDS,panel,grid,effects,masks,digest,settings,weights)


def encode(x):
    return dict(shape=list(x.shape),values=base64.b64encode(x.astype('<f4',copy=False).tobytes()).decode(),
                sha256=digest(x))


def calibration(s,site,bs):
    rows=panel()
    per_layer={i:[] for i in range(site,len(s.layers))}
    rhs=[]
    y=[]
    first=[]
    def record(i,m,args):
        per_layer[i].append(args[0][:,s.e:].contiguous().cpu().numpy())
    def values(m,args,v):
        rhs.append(v[:,s.r].contiguous().cpu().numpy())
    with hooks() as put:
        att=s.layers[site].self_attn
        put(att.v_norm if hasattr(att,'v_norm') else att.v_proj,values)
        for i in per_layer:put(s.layers[i].mlp.down_proj,partial(record,i),pre=True)
        for j in range(0,len(rows),bs):
            x=rows[j:j+bs]
            tokens=s.batch([(n,b) for n,b,h in x],[h for n,b,h in x])
            assert tokens.shape[1]==s.e+3
            o=s.m.model(tokens,use_cache=False)
            h=o.last_hidden_state[:,s.e]
            first.append(h.contiguous().cpu().numpy())
            y.append(s.m.lm_head(h).argmax(-1).tolist())
    z=np.concatenate(first).reshape(243,4,-1)
    error=float(np.max(np.abs(z-z[:,:1])))
    assert error<.005,error
    ids=np.concatenate(y).reshape(243,4)
    assert (ids==ids[:,:1]).all()
    values=np.concatenate(rhs).reshape(27,9,4,-1)
    assert np.max(np.abs(values-values[:,:,:1]))<.005
    proto=values.mean((0,2),dtype=np.float64).astype(np.float32)
    measured=np.stack([effects(np.concatenate(z)) for z in per_layer.values()])
    assert measured.shape==(len(s.layers)-site,4,3,s.c.intermediate_size)
    info=dict(rows=rows,fields=FIELDS,histories_error=error,prototypes=encode(proto),
              effects=encode(measured),assignments={k:digest(a) for k,a in masks(measured).items()})
    return torch.from_numpy(proto).cuda(),weights(measured),info


def pair_mix(h,w):
    # Keep the exact endpoints even when the activation is small relative
    # to the other endpoint. Both copies receive the same selected tensor.
    x,y=h.unbind(0)
    z=x*(1-w)+y*w
    return torch.stack((z,z))


def greedy(out):
    t=out.logits[:,-1]
    v=t.argmax(-1)
    p=t.gather(-1,v[:,None])[:,0]
    t.scatter_(1,v[:,None],-torch.inf)
    return v,p-t.amax(-1)


class Trial:
    def __init__(self,s,rows,means,setting,width):
        self.n=len(rows)
        self.s=s
        self.width=width
        self.setting=setting
        self.site=SITES[s.key]
        self.read=s.layers[self.site].self_attn
        self.dim=self.read.head_dim
        self.original=s.batch([(n,b) for n,b,d in rows])
        self.target=s.batch([(n,d) for n,b,d in rows])
        assert (self.original[:,:s.r]==self.target[:,:s.r]).all()
        self.base=s.m.model(torch.cat((self.original,self.target))[:,:-1],use_cache=True).cache
        assert self.base.get_seq_length()==s.e==s.r+1
        rhs=self.base.layers[self.site].values[:,:,s.r].contiguous()
        self.b,self.d=rhs.chunk(2)
        _,b,d=torch.tensor(rows,device='cuda').T
        v=(means[d-1]-means[b-1]).view_as(self.b)
        self.changed={'mean':self.b+v,'actual':self.d}
        self.err=[]
        heads=self.read.o_proj.in_features//self.dim
        self.allow=torch.ones(heads,dtype=torch.bool,device='cuda')
        if s.key=='q25':
            self.allow[:]=False
            self.allow[[7,8]]=True
        self.allow=self.allow[None,None,None,:,None]

    def begin(self,idx):
        memo=copy.deepcopy(self.base)
        memo.reorder_cache(idx)
        return memo

    def native(self):
        # Ordinary generation for both endpoints, with no interventions.
        memo=self.begin(torch.arange(2*self.n,device='cuda'))
        token=torch.cat((self.original,self.target))[:,-1:]
        ids=[]
        for t in range(4):
            out=self.s.m(token,cache=memo,use_cache=True,logits_to_keep=1)
            token=out.logits[:,-1].argmax(-1,keepdim=True)
            ids.append(token[:,0])
            memo=out.cache
        return torch.stack(ids,1).view(2,self.n,4)

    def twin(self,x):
        return x.unflatten(0,(2,self.k,self.n))

    def read_pair(self,m,args):
        z=self.twin(args[0]).unflatten(-1,(-1,self.dim))
        a,b=z.unbind(0)
        alt=torch.where(self.allow,b,a)
        return (torch.stack((a,alt)).flatten(0,2).flatten(-2),)

    def detect(self,i,m,args):
        x,y=self.twin(args[0]).unbind(0)
        if i==self.site:self.direct=y-x
        else:self.err.append((y-x-self.direct).abs().amax())

    def shared(self,m,args):
        # A single input to all recurrent and attention modules above the
        # selected layer, and to final normalization. Residual skips remain.
        h=pair_mix(self.twin(args[0]),self.shared_weight)
        return (h.flatten(0,2),)

    def channel(self,i,m,args):
        activations=self.twin(args[0])
        w=self.channel_weight[:,i-self.site,self.t,None,None,:]
        return (pair_mix(activations,w).flatten(0,2),)

    def run(self,keys,reference=False):
        """In a reference pair, both input histories follow the edited stream."""
        s=self.s
        self.k=len(keys)
        choices=[self.setting[k] for k in keys]
        initial=torch.arange(self.n,device='cuda').repeat(2*self.k)
        memo=self.begin(initial)
        v=self.twin(memo.layers[self.site].values)
        replacement=torch.stack([self.changed[choice[2]] for choice in choices])
        if reference:
            assert list(keys)==['original','full','actual']
            replacement[0]=self.b
        v[1,:,:,:,s.r,:]=replacement
        token=self.original[:,-1:].repeat(2*self.k,1)
        self.channel_weight=torch.from_numpy(np.stack([x for x,w,src in choices])).cuda()
        shares=torch.from_numpy(np.stack([w for x,w,src in choices])).cuda()
        ids=[]
        gaps=[]
        with hooks() as put:
            put(self.read.o_proj,self.read_pair,pre=True)
            if not reference:
                for i in range(self.site,len(s.layers)):
                    layer=s.layers[i]
                    if i>self.site:put(layer.input_layernorm,self.shared,pre=True)
                    put(layer.post_attention_layernorm,partial(self.detect,i),pre=True)
                    put(layer.mlp.down_proj,partial(self.channel,i),pre=True)
                put(s.m.model.norm,self.shared,pre=True)
            for t in range(4):
                if t==3:
                    # The cache can change storage during generation.
                    self.twin(memo.layers[self.site].values)[1,:,:,:,s.r,:]=self.b
                self.t=min(t,2)
                self.shared_weight=shares[:,self.t,None,None,None]
                out=s.m(token,cache=memo,use_cache=True,logits_to_keep=1)
                y,g=greedy(out)
                memo=out.cache
                token=y[:,None]
                if reference:
                    ids.append(self.twin(y))
                    # The first copy supplies unchanged heads, so it too must
                    # see the edited branch's history at the next query.
                    token=self.twin(y)[1].reshape(-1,1).repeat(2,1)
                else:
                    h=self.twin(y)
                    self.err.append((h[0]!=h[1]).float().amax())
                    ids.append(h[0])
                    gaps.append(self.twin(g)[0])
        if reference:return torch.stack(ids,-1)
        return torch.stack(ids,-1),torch.stack(gaps,-1)

    def get(self):
        native=self.native()
        separate=self.run(['original','full','actual'],reference=True)
        names=list(self.setting)
        out=[self.run(names[i:i+self.width]) for i in range(0,len(names),self.width)]
        ids,gaps=[torch.cat(x) for x in zip(*out)]
        assert torch.isfinite(gaps).all()
        err=float(torch.stack(self.err).max())
        assert err<.005,err
        controls=torch.stack((native[0],native[1],separate[0,0],*separate[1].unbind(0)))
        return dict(controls=controls.tolist(),ids=ids.tolist(),gaps=gaps.tolist(),error=err)


@torch.inference_mode()
def main(key,bs,width,pilot=False):
    torch.set_float32_matmul_precision('highest')
    if key=='q35s':torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model(key)
    s.m.float()
    rows=grid()
    if pilot:rows=rows[:bs]
    with sdpa_kernel(SDPBackend.MATH):
        code,design,cal=calibration(s,SITES[key],36)
        print('calibration',cal['histories_error'],time.ctime(),flush=True)
        assert list(design)==list(settings())
        for tag,prefix in PROMPTS.items():
            s.prefix=prefix
            s.r=len(s.encode(prefix+'37*'))
            s.e=s.r+1
            name=key+'_channel_routes_'+tag
            out=dict(cal=cal,meta=dict(s.meta(),dtype='float32',attention='math',tf32=False),
                     key=key,site=SITES[key],bs=bs,width=width,tag=tag,cases=rows,settings=settings())
            stage=Resume(name+('_pilot' if pilot else ''),out,['channel_routes','channel_plan','../factor_split/split_plan'])
            out['parts']=[]
            for i in range(0,len(rows),bs):
                def run():return Trial(s,rows[i:i+bs],code,design,width).get()
                part=run() if pilot else stage(i,run)
                out['parts'].append(part)
                a=np.array(part['ids'])
                c=np.array(part['controls'])
                repeated=[(a[0],c[j]) for j in (0,2,3)]+[(a[1],c[4]),(a[2],c[5]),(a[1],a[-2]),(a[0],a[-1])]
                diffs=[int(np.sum((x!=y).any(1))) for x,y in repeated]
                print(key,tag,i,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,
                      part['error'],diffs,flush=True)
            if not pilot:archive(name,out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
