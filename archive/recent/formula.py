"""Test the closed-form current-position contribution of a lag-one V change."""
import time,sys
from unittest.mock import patch
import torch
import torch.nn.functional as F
from short_sequence import followup_model
from runtime import archive
from batches import Resume
from fixed_input import decode,source
from interchange import hooks
from fixed_plan import grid
from formula_plan import calibration,ARMS,variants
from tap import Taps,module,ids
from tap_plan import foil

def coefficient(q,k,beta):
    '''Current query times the rank-one update to the per-head matrix state.'''
    def normalize(t):
        t=t.float()
        return t*torch.rsqrt(t.square().sum(-1,keepdim=True)+1e-6)
    h=beta.size(-1)//k.size(-2)
    x=(normalize(q)*normalize(k)).sum(-1)*(q.size(-1)**-.5)
    return (beta.float()*x.repeat_interleave(h,-1)).unsqueeze(-1)

class Formula:
    def __init__(self,s):
        self.s=s
        self.taps=Taps(s)
        self.u=s.r-2
        self.sites=self.taps.sites
        self.start=self.sites[0]
        assert self.sites==([15,19] if s.key=='q35s' else [19,23])
        self.mod=module(s)
        self.f=self.mod.causal_conv1d_forward
        self.g=self.mod.torch_chunk_gated_delta_rule
        self.k={k:i for i,k in enumerate(ARMS)}
        self.active={i:a for i,a in self.taps.blocks.items()if i<self.start}
        self.rescale={}
        self.values={}
        self.checks={}
        self.calibrate()

    def calibrate(self):
        x=ids(self.s,calibration())
        assert x.size(1)==self.u+1
        def conv(conv,h,cache,i,*args,**kw):
            self.i=i
            old=self.f(conv,h,cache,i,*args,**kw)
            if i not in self.active:return old
            a=self.active[i]
            assert a.conv1d is conv and a.activation=='silu' and cache is None
            assert conv.groups==conv.in_channels==conv.out_channels and conv.dilation==(1,)
            d=a.value_dim
            w=conv.weight[-d:,0].float()
            # Kernel index -1 multiplies the current token, -2 the previous one.
            part=h[:,-d:,-w.size(1):].float()*w
            lag=part[:,:,-2]
            no=part.sum(-1)-lag
            if conv.bias is not None:no+=conv.bias[-d:].float()
            real=F.silu(no+lag)
            v=old[:,-d:,-1].float()
            self.checks[i]={'conv':[(v-real).square().double().sum().item(),v.square().double().sum().item()]}
            tens=self.taps.at_t[i].float()*w[:, -2]
            means=F.silu(no.mean(0)[None]+tens)
            self.values[i]=means.view(9,a.num_v_heads,a.head_v_dim)
            return old
        def update(q,k,v,*args,**kw):
            i=self.i
            if i in self.active:
                c=coefficient(q[:,-1],k[:,-1],kw['beta'][:,-1])
                self.rescale[i]=c.mean(0)
                self.checks[i]['coefficient']=c.squeeze(-1).tolist()
            return self.g(q,k,v,*args,**kw)
        with patch.object(self.mod,'causal_conv1d_forward',conv),patch.object(self.mod,'torch_chunk_gated_delta_rule',update):
            self.s.m.model(x,use_cache=False)
        assert list(self.rescale)==list(self.active)

    def group(self,t):
        return t.unflatten(0,(len(ARMS),self.n))
    def conv(self,conv,h,cache,i,*args,**kw):
        self.i=i
        y=self.f(conv,h,cache,i,*args,**kw)
        if i not in self.active:return y
        a=self.active[i]
        d=a.value_dim
        assert cache is None and a.conv1d is conv
        z=h.clone()
        x=self.group(z)[:,:,-d:,self.u-1]
        # Only branches used to measure or calculate the immediate change
        # need the donor activation. The frozen table uses no such quantity.
        self.changed=['full','now','future','computed','coefficient']+variants(i)
        for name in self.changed:x[self.k[name]]=x[1]
        new=self.f(conv,z,cache,i,*args,**kw)
        self.old=y[:,-d:,self.u].float()
        self.new=new[:,-d:,self.u].float()
        return y
    def update(self,q,k,v,*args,**kw):
        raw,state=self.g(q,k,v,*args,**kw)
        i=self.i
        if i not in self.active:return raw,state
        self.seen.append(i)
        assert kw['use_qk_l2norm_in_kernel'] and kw['initial_state'] is None and state is None
        a=self.active[i]
        u=self.u
        assert torch.equal(v[:,u].flatten(1).float(),self.old)
        shape=(-1,a.num_v_heads,a.head_v_dim)
        c=self.group(coefficient(q[:,u],k[:,u],kw['beta'][:,u]))
        d=self.group((self.new-self.old).view(*shape))
        diff=c*d
        z=v.clone()
        z[:,u]=self.new.view(*shape).to(z.dtype)
        alt,_=self.g(q,k,z,*args,**kw)
        y=self.group(raw.clone())
        t=self.group(alt)
        old=self.group(raw)
        at=self.k
        assert torch.equal(old[:3],t[:3])
        assert torch.equal(old[:,:,:u],t[:,:,:u])
        y[at['full']]=t[at['full']]
        y[at['future'],:,u+1:]=t[at['future'],:,u+1:]
        y[at['now'],:,u]=t[at['now'],:,u]
        def add(label,change):
            j=at[label]
            y[j,:,u]=(old[j,:,u].float()+change).to(y.dtype)
        for label in ['computed']+variants(i):add(label,diff[at[label]])
        mean=self.rescale[i]
        add('coefficient',mean*d[at['coefficient']])
        # No activation from a reassigned test prefix enters this calculation.
        code=self.values[i]
        fixed=code[self.donor]-code[self.orig]
        shift=mean*fixed
        add('fixed_V',c[at['fixed_V']]*fixed)
        for name in ['table','stop','table01' if i<2 else 'table_late']:add(name,shift)
        add('negative',-shift)
        add('wrong',mean*(code[self.wrong]-code[self.orig]))
        j=at['now']
        actual=t[j,:,u].float()-old[j,:,u].float()
        if len(self.seen)<=len(self.active):
            # Record one set per left prefix and b on the first prompt pass.
            pred=diff[j]
            def sq(x):return x.square().sum((-2,-1),dtype=torch.float64)
            self.stats[i]=torch.stack([sq(actual),sq(actual-pred),sq(actual-shift),
                           sq(actual-mean*d[j]),sq(actual-c[j]*fixed)],-1).tolist()
        return y.flatten(0,1),state

    def at_source(self,h):
        z=self.group(h.clone())
        u=self.u
        a=self.k
        z[a['stop'],:,u]=z[0,:,u]
        z[a['through'],:,u]=z[a['table'],:,u]
        return z.flatten(0,1)
    def at_output(self,h):
        z=self.group(h.clone())
        e=self.s.e
        a=self.k
        z[a['stop'],:,:e]=z[a['table'],:,:e]
        z[a['through'],:,:e]=z[0,:,:e]
        return (z.flatten(0,1),)
    def run(self,rows):
        self.n=len(rows)
        self.seen=[]
        self.stats={}
        s=self.s
        alt=[(10*foil(n//10)+n%10,b)for n,b in rows]
        self.orig=torch.tensor([n//10-1 for n,b in rows],device='cuda')
        self.donor=torch.tensor([n//10-1 for n,b in alt],device='cuda')
        self.wrong=torch.tensor([foil(n//10)-1 for n,b in alt],device='cuda')
        x=s.batch(rows).repeat(len(ARMS),1)
        self.group(x)[1]=s.batch(alt)
        with hooks()as add,patch.object(self.mod,'causal_conv1d_forward',self.conv),patch.object(self.mod,'torch_chunk_gated_delta_rule',self.update):
            for i in self.sites:
                a=s.layers[i].self_attn
                add(source(a),lambda m,w,h:self.at_source(h))
                add(a.o_proj,lambda m,w:self.at_output(w[0]),pre=True)
            y=self.group(decode(s,x))
        assert torch.equal(y[0],y[2]) and self.seen==4*list(self.active)
        return {k:y[j].tolist()for j,k in enumerate(ARMS)},{str(k):v for k,v in self.stats.items()}

@torch.inference_mode()
def main(bs,pilot=False,key='q35s'):
    assert key in ('q35s','q35m','q35b')
    s=followup_model(key)
    test=Formula(s)
    rows=grid()
    out=dict(meta=s.meta(),bs=bs,rows=rows,sites=test.sites,calibration=calibration(),checks=test.checks,
             ids={},stats={})
    archive_key=key+'_formula'
    resume=Resume(archive_key,out,['formula','formula_plan','tap','tap_plan','fixed_input','fixed_plan'])
    for j in range(0,len(rows),bs):
        part=rows[j:j+bs]
        padded=part+[part[0]]*(bs-len(part))
        y,z=resume(j,lambda:test.run(padded))
        for label,d in [('ids',y),('stats',z)]:
            for k,v in d.items():out[label].setdefault(k,[]).extend(v[:len(part)])
        if j%(bs*5)==0:print(j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    archive(archive_key,out)
if __name__=='__main__':main(int(sys.argv[2]),'pilot'in sys.argv,sys.argv[1])
