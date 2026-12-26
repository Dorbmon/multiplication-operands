"""Pass one tens digit into a fixed left prefix just at lag one of V.

No requested digit pair is used by the lag-only computations. The ordinary
left prefixes enter only the pair/realU controls. Neither lookup sees any
continuation of the current equation.
"""
import time,sys
from unittest.mock import patch
import torch
import numpy as np
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from interchange import hooks
from fixed_input import Constant,source,lookups,decode
from fixed_plan import grid,BACKGROUNDS,SITES
from tap_plan import tens,foil,channel_plan,choices,modes

def recurrent(s):
    return {j:l.linear_attn for j,l in enumerate(s.layers[:max(SITES[s.key])]) if hasattr(l,'linear_attn')}


def module(s):
    names={type(a).__module__ for a in recurrent(s).values()}
    assert len(names)==1
    return sys.modules[names.pop()]

def ids(s,inputs):
    return torch.tensor([s.bos+s.encode(s.prefix+str(x))for x in inputs],device='cuda')

class Taps:
    def __init__(self,s):
        self.s=s
        self.sites=SITES[s.key]
        self.at_t={}
        self.values={}
        self.units={}
        self.blocks=recurrent(s)
        self.index={a.conv1d:i for i,a in self.blocks.items()}
        def capture(i,h):
            size=self.blocks[i].value_dim
            self.at_t[i]=h[:,-1,-size:].clone()
        def value(i,h):self.values[i]=h[:,-1].flatten(1).clone()
        tokens=ids(s,range(1,10))
        assert tokens.size(1)==s.r-2
        with hooks()as add:
            for i,a in self.blocks.items():
                add(a.in_proj_qkv,lambda m,t,h,i=i:capture(i,h))
            for i in self.sites:
                add(source(s.layers[i].self_attn),lambda m,t,h,i=i:value(i,h))
            s.m.model(tokens,use_cache=False)
        assert set(self.at_t)==set(self.blocks) and set(self.values)==set(self.sites)
        self.offsets={}
        energies=[]
        start=0
        for i,a in self.blocks.items():
            assert a.conv1d.groups==a.conv1d.in_channels==a.conv1d.out_channels
            stop=start+a.value_dim
            self.offsets[i]=start,stop
            start=stop
            x=self.at_t[i].double()*a.conv1d.weight[-a.value_dim:,0,-2].detach().to('cuda',torch.float64)
            energies.append((x-x.mean(0)).square().sum(0).cpu().numpy())
        self.energy=np.concatenate(energies)
        self.sets=channel_plan(self.energy)
        self.mask=torch.zeros(len(choices()),len(self.energy),device='cuda',dtype=torch.bool)
        self.mask[1]=True
        for j,k in enumerate(choices()[2:],start=2):
            self.mask[j,self.sets[k]]=True
        assert torch.equal(~self.mask[choices().index('top')],self.mask[choices().index('rest')])
        print('active',len(self.energy),[(k,len(t)) for k,t in self.sets.items()])
    def conv(self,conv,h,cache,layer,*args,**kw):
        if layer>=max(self.sites):return self.fn(conv,h,cache,layer,*args,**kw)
        assert self.index[conv]==layer and cache is None
        self.seen.append(layer)
        lo,hi=self.offsets[layer]
        old=self.fn(conv,h,cache,layer,*args,**kw)
        size=hi-lo
        # Alter only the projected input at T. Use only the output at U,
        # so no recurrent step at the previous position sees the change.
        changed=h.clone()
        z=changed[:,-size:,-2].unflatten(0,(len(choices()),-1))
        z.copy_(torch.where(self.mask[:,None,lo:hi],self.at_t[layer][None,self.requested-1],z))
        new=self.fn(conv,changed,cache,layer,*args,**kw)
        result=old.clone()
        result[:,-size:,-1]=new[:,-size:,-1]
        assert torch.equal(result[:self.n],old[:self.n])
        return result
    def collect(self,bg,bs):
        s=self.s
        result={i:[]for i in self.sites}
        rows=[10*a+u for a in tens() for u in range(10)]
        assert bg not in tens()
        def capture(i,h):
            x=h[:,-1].flatten(1).unflatten(0,(len(choices()),-1))
            result[i].append(x[:,:self.kept].transpose(0,1).clone())
        mod=module(s)
        self.fn=mod.causal_conv1d_forward
        with hooks()as add,patch.object(mod,'causal_conv1d_forward',self.conv):
            for i in self.sites:add(source(s.layers[i].self_attn),lambda m,a,h,i=i:capture(i,h))
            for j in range(0,len(rows),bs):
                part=rows[j:j+bs]
                self.kept=len(part)
                part+=[part[0]]*(bs-len(part))
                self.n=len(part)
                self.requested=torch.tensor([n//10 for n in part],device='cuda')
                x=ids(s,[bg*10+n%10 for n in part])
                assert x.size(1)==s.r-1 and torch.all(x[:,-2]==s.digits[bg])
                self.seen=[]
                s.m.model(x.repeat(len(choices()),1),use_cache=False)
                assert self.seen==list(self.blocks)
        # Store each table separately for the two fixed tens. Unused entries
        # are absent from the dictionary, including the fixed tens itself.
        self.units[bg]={}
        for i,parts in result.items():
            y=torch.cat(parts)
            assert y.shape[:2]==(len(rows),len(choices()))
            z=y[:,0].view(len(tens()),10,-1)
            assert torch.equal(z,z[:1].expand_as(z))
            self.units[bg][i]={n:v for n,v in zip(rows,y)}

class Arithmetic(Constant):
    def __init__(self,s,taps,ref):
        self.s=s
        self.data=ref
        self.taps=taps
        self.labels=modes()
        self.k={k:j for j,k in enumerate(self.labels)}
    def values(self,i,h):
        z=self.group(h.clone())
        x=z.flatten(3)
        t=self.s.r-3
        u=t+1
        r=self.s.r
        assert torch.equal(x[:,:,:r+1],x[:1,:,:r+1].expand_as(x[:,:,:r+1]))
        x[1,:,t:r+1]=x[0,:,t:r+1]
        x[2:,:,r]=self.data[i]['right'][self.mult-1].to(x.dtype)
        left=self.data[i]['pair'][self.nums-10]
        x[2,:,t:u+1]=left.to(x.dtype)
        x[3,:,u]=left[:,1].to(x.dtype)
        x[4,:,t]=self.taps.values[i][self.nums//10-1]
        x[4,:,u]=self.lookup[i][:,1]
        x[5,:,u]=self.alternative[i]
        x[6:,:,u]=self.lookup[i].transpose(0,1)
        assert torch.equal(x[6:,:,t],x[:1,:,t].expand_as(x[6:,:,t]))
        return z.flatten(0,1)
    def run(self,anchor,part):
        self.bg=anchor[0]//10
        self.lookup={}
        self.alternative={}
        for i in self.data:
            v=self.taps.units[self.bg][i]
            self.lookup[i]=torch.stack([v[n]for n,_ in part])
            self.alternative[i]=torch.stack([v[10*foil(n//10)+n%10][1]for n,_ in part])
        return super().run(anchor,part)

@torch.inference_mode()
def main(key,bs):
    s=followup_model(key)
    assert key in ('q35s','q35m','q35b')
    taps=Taps(s)
    for n,b in BACKGROUNDS.values():taps.collect(n//10,bs)
    ref=lookups(s,90)
    experiment=Arithmetic(s,taps,ref)
    rows=grid()
    o=dict(meta=s.meta(),bs=bs,rows=rows,sites=taps.sites,offsets=taps.offsets,energy=taps.energy.tolist(),
          sets={k:v.tolist() for k,v in taps.sets.items()},ids={})
    stage=Resume(key+'_tap',o,['tap','tap_plan','fixed_input','fixed_plan'])
    for a,anchor in BACKGROUNDS.items():
        for j in range(0,len(rows),bs):
            part=rows[j:j+bs]
            batch=part+[part[0]]*(bs-len(part))
            y=stage(a+str(j),lambda:experiment.run(anchor,batch))
            for k,v in y.items():o['ids'].setdefault(a+'_'+k,[]).extend(v[:len(part)])
            if j%(bs*5)==0:
                print(key,a,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(key+'_tap',o)

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
