"""Decompose a joint write at each post-read MLP, with direct suffix replays."""
import sys
import time
import torch
import torch.nn.functional as F
from interchange import hooks
from short_sequence import followup_model
from runtime import archive
from scoring import load,Scores,rank_heads
from panel import rectangles

class Capture:
    def __init__(self,s,site):
        self.s=s
        self.i=site
        self.layers=range(site,len(s.layers))

    # The experiment can change the demonstration prefix between phases.
    # Always read positions from the active tokenizer configuration.
    @property
    def e(self):
        return self.s.e

    @property
    def r(self):
        return self.s.r

    def group(self,x):return x.unflatten(0,(8,self.n))

    def value(self,m,a,h):
        z=self.group(h.clone())
        # base, X, Y, goal on their own suffixes; B,L,R,J on the candidate
        # suffix. The first four are reserved for clean eligibility and
        # supplying the two source values, never the goal's activations.
        l=slice(self.r-3,self.r-1)
        for i in (5,7):z[i,:,l]=z[1,:,l]
        for i in (6,7):z[i,:,self.r]=z[2,:,self.r]
        return z.flatten(0,1)

    def restore(self,m,a):
        z=self.group(a[0].clone())
        z[5:,:,:self.e]=z[4:5,:,:self.e]
        return (z.flatten(0,1),)

    def ids(self,h):
        return torch.cat([self.s.m.lm_head(b.contiguous()).argmax(-1) for b in h[:,self.e:].split(64)])
    def capture(self,part):
        s=self.s
        self.n=len(part)
        groups=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]))
        prompt=[s.batch(g,[n*b for n,b in g]) for g in groups]
        candidate=s.batch(groups[0],[n*b for n,b in groups[3]])
        inputs=torch.cat(prompt+[candidate]*4)
        fields={i:{} for i in self.layers}
        with hooks() as add:
            att=s.layers[self.i].self_attn
            add(att.v_proj,self.value)
            add(att.o_proj,self.restore,pre=True)
            def save(i,key,h):
                fields[i][key]=self.group(h)[4:,:,self.e:].clone()
            def complete(i,kw,h):
                fields[i]['kw']=kw
                fields[i]['hidden']=self.group(h)[7].clone()
            for i in self.layers:
                layer=s.layers[i]
                add(layer.post_attention_layernorm,lambda m,a,h,i=i:save(i,'x',a[0]))
                add(layer.mlp,lambda m,a,h,i=i:save(i,'z',a[0]))
                add(layer.mlp,lambda m,a,h,i=i:save(i,'y',h))
                add(layer,lambda m,a,kw,h,i=i:complete(i,kw,h),kw=True)
            native=s.m.model(inputs,use_cache=False).last_hidden_state
            result=self.group(self.ids(native))
        return fields,result

    def variants(self,i,fields):
        layer=self.s.layers[i]
        mlp=layer.mlp
        x,z,y=[fields[i][k] for k in ['x','z','y']]
        def plus(t):return t[1].float()+t[2].float()-t[0].float()
        def mixed(z):
            # Cross terms evaluated in float32 before the intervention.
            z=z[:3].float()
            g=mlp.act_fn(F.linear(z,mlp.gate_proj.weight.float()))
            v=F.linear(z,mlp.up_proj.weight.float())
            c=(g[1]-g[0])*(v[2]-v[0])+(g[2]-g[0])*(v[1]-v[0])
            return F.linear(c,mlp.down_proj.weight.float())
        orig=plus(y)
        joint=y[3].float()
        cross=mixed(z)
        act=mlp(plus(z).to(x.dtype)).float()
        new=mlp(layer.post_attention_layernorm(plus(x).to(x.dtype))).float()
        gate=act-(orig+cross)
        norm=new-act
        inherited=joint-new
        delta=joint-orig
        error=(delta-cross-gate-norm-inherited).abs().max()
        assert error<.001
        def measures(t):
            return torch.stack([t.norm(dim=-1),(t*delta).sum(-1)],-1)
        diag={k:measures(v) for k,v in [('cross',cross),('gate',gate),('norm',norm),('input',inherited),('total',delta)]}
        variants={'same':joint,'output_sum':orig,'input_sum':new,'no_local':joint-(new-orig),
                  'no_cross':joint-cross,'no_gate':joint-gate,'no_norm':joint-norm,'only_cross':orig+cross}
        return variants,diag

    def run(self,part):
        fields,y=self.capture(part)
        result={k:v for k,v in zip(['base','X','Y','goal','B','L','R','J'],y)}
        stats={}
        for i in self.layers:
            f=fields[i]
            variants,diag=self.variants(i,fields)
            for k,v in diag.items():stats[f'{i}_{k}']=v
            x=f['hidden'][None].repeat(len(variants),1,1,1)
            x[:,:,self.e:]=f['x'][3][None]+torch.stack(list(variants.values())).to(x.dtype)
            assert torch.equal(x[0],f['hidden'])
            x=x.flatten(0,1)
            for j in range(i+1,len(self.s.layers)):
                x=self.s.layers[j](x,**fields[j]['kw'])
            ids=self.group(self.ids(self.s.m.model.norm(x)))
            for k,v in zip(variants,ids):result[f'{i}_{k}']=v
            assert torch.equal(ids[0],result['J']),(i,int((ids[0]!=result['J']).sum()))
        return result,stats

@torch.inference_mode()
def main(key,bs):
    torch.set_float32_matmul_precision('highest')
    assert key in ['q25','q35s','q35m','q35b']
    s=followup_model(key)
    assert all(next(l.parameters()).is_cuda for l in s.layers),'Use fully resident layers for direct prefix reuse'
    dev=Scores(load(key+'_dev'))
    i=dev.select()['full']
    choice=rank_heads(dev,Scores(load(key+'_heads')))[i]
    g=Capture(s,i)
    cases=rectangles()
    result=dict(meta=s.meta(),cases=cases,bs=bs,site=i,choice=choice,ids={},stats={})
    for j in range(0,len(cases),bs):
        ids,stats=g.run(cases[j:j+bs])
        for label,vals in [('ids',ids),('stats',stats)]:
            for k,v in vals.items():result[label].setdefault(k,[]).extend(v.tolist())
        print(key,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_interactions',result)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
