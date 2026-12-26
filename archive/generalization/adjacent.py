"""Does a tens-to-units change also write the digit into an operator?"""
import gzip, hashlib, json, sys, time
from unittest.mock import patch
import torch
from panel_shift import DATA, ROOT
from adjacent_plan import PREFIX,SITE,ORDER,NAMES,HEADS,rows,channel_masks,arms
from batches import Resume
from runtime import Model
from interchange import hooks
from fixed_input import source
from formula import Formula
from route_parts import pack
from tap import ids

def tokens(s,values):
    return torch.tensor([s.bos+s.encode(PREFIX+v)for v in values],device='cuda')

class Prefix:
    """All prefixes stop at S or O. None can see the trailing operand."""
    def __init__(self,s):
        self.s=s
        self.form=Formula(s)
        assert self.form.start==SITE
        self.pos={k:i for i,k in enumerate(NAMES)}
        self.m,self.offsets=channel_masks()
        assert self.offsets=={i:list(self.form.taps.offsets[i])for i in self.form.active}
        m=torch.zeros((len(NAMES),24576),device='cuda',dtype=torch.bool)
        m[self.pos['lag']]=True
        for i,(a,b) in self.offsets.items():m[self.pos['early' if i<2 else 'late'],a:b]=True
        for k,loc in self.m.items():m[self.pos[k],loc]=True
        self.masks=m
        self.at=source(s.layers[SITE].self_attn)
        # Ordinary units values, averaged over all ten units within tens.
        y=[]
        with hooks()as add:
            add(self.at,lambda m,t,h:y.append(h[:,-1].flatten(1).clone()))
            for k in range(10,100,30):s.m.model(ids(s,range(k,k+30)),use_cache=False)
        self.avg=torch.cat(y).unflatten(0,(9,10)).float().mean(1)
        self.first=self.form.taps.values[SITE].flatten(1)
        self.mod=self.form.mod
    def group(self,x):return x.unflatten(0,(len(NAMES),self.n))
    def conv(self,conv,h,cache,i,*args,**kw):
        self.i=i
        f=self.form
        if i not in f.active:return f.f(conv,h,cache,i,*args,**kw)
        assert cache is None and f.active[i].conv1d is conv
        a,b=self.offsets[i]
        z=h.clone()
        x=self.group(z)[:,:,-(b-a):,-2]
        x.copy_(torch.where(self.masks[:,None,a:b],x[1],x))
        old=f.f(conv,h,cache,i,*args,**kw)
        new=f.f(conv,z,cache,i,*args,**kw)
        # Change only the value at O. Earlier states including S stay intact.
        old[:,-(b-a):,-1]=new[:,-(b-a):,-1]
        return old
    def update(self,q,k,v,*args,**kw):
        f=self.form
        h,st=f.g(q,k,v,*args,**kw)
        if self.i not in f.active:return h,st
        self.seen.append(self.i)
        bank=f.values[self.i]
        change=f.rescale[self.i]*(bank[self.new]-bank[self.old])
        y=self.group(h.clone())
        for name,sign in [('predicted',1),('negative',-1)]:
            x=y[self.pos[name],:,-1]
            x.copy_((x.float()+sign*change).to(h.dtype))
        return y.flatten(0,1),st
    def part(self,pairs):
        self.n=len(pairs)
        self.old,self.new=torch.tensor(pairs,device='cuda').T-1
        x=tokens(self.s,[str(b)+'*'for b,d in pairs]).repeat(len(NAMES),1)
        self.group(x)[1]=tokens(self.s,[str(d)+'*'for b,d in pairs])
        self.group(x)[-1]=tokens(self.s,[str(d)+'+'for b,d in pairs])
        self.seen=[]
        rec=[]
        with hooks()as add,patch.object(self.mod,'causal_conv1d_forward',self.conv),patch.object(
               self.mod,'torch_chunk_gated_delta_rule',self.update):
            add(self.at,lambda m,a,h:rec.append(self.group(h[:,-2:].flatten(2)).clone()))
            self.s.m.model(x,use_cache=False)
        assert self.seen==list(self.form.active)
        z=rec[0]
        assert torch.equal(z[0,:,0].expand_as(z[2:-1,:,0]),z[2:-1,:,0])
        assert torch.equal(z[1,:,0],z[-1,:,0])
        s={k:z[j]for k,j in self.pos.items()}
        alt=z[0].clone()
        alt[:,0]=self.first[self.new]
        alt[:,1]=(z[0,:,1].float()+self.avg[self.new]-self.avg[self.old]).to(z.dtype)
        s['prior']=alt
        return s
    def bank(self,size):
        parts=[self.part(ORDER[j:j+size]) for j in range(0,len(ORDER),size)]
        t={k:torch.cat([v[k]for v in parts]) for k in parts[0]}
        t['average']=t['prior']
        return t

class Trial:
    def __init__(self,s,bank):
        self.s=s
        self.bank=bank
        self.a=arms()
        self.names=list(self.a)
        self.partials={j:[h for h in HEADS if h not in item[2]]for j,item in enumerate(self.a.values())if item[2]!=HEADS}
        self.mates={j:i+len(self.a)for i,j in enumerate(self.partials)}
        self.count=len(self.names)+len(self.mates)
        self.r=len(s.bos+s.encode(PREFIX))
        self.e=self.r+4
        self.att=s.layers[SITE].self_attn
        assert self.att.o_proj.in_features==len(HEADS)*self.att.head_dim
        self.both={}
        for j,(u,v,_)in enumerate(self.a.values()):
            if j<2:continue
            for ix,key in enumerate((u,v)):
                if key!='unchanged':self.both.setdefault((key,ix),[]).append(j)
    def group(self,x):return x.unflatten(0,(self.count,self.n))
    def change(self,m,a,h):
        z=self.group(h.clone())
        x=z.flatten(3)
        for (k,i),jx in self.both.items():
            if k in ('live','live_base'):new=x[int(k=='live'),:,self.r+i]
            else:new=self.bank[k][self.index,i]
            x[jx,:,self.r+i]=new
        if self.t==0:
            def err(u,v):return (u.float()-v.float()).square().double().sum(-1)
            p=x[0,:,self.r:self.r+2]
            q=x[1,:,self.r:self.r+2]
            self.checks=torch.stack([err(p,self.bank['base'][self.index]),err(q,self.bank['target'][self.index]),
                                err(p,q)],1).tolist()
        return z.flatten(0,1)
    def mask(self,m,a):
        y=self.group(a[0].clone())
        y[2:,:,:self.e]=y[0:1,:,:self.e].clone()
        g=y.unflatten(-1,(len(HEADS),self.att.head_dim))
        for j,off in self.partials.items():
            g[j,:,self.e:,off]=g[self.mates[j],:,self.e:,off]
        return (y.flatten(0,1),)
    def run(self,part):
        self.n=len(part)
        self.index=[ORDER.index((b,d))for n,b,d in part]
        x=tokens(self.s,[f'{b}*{n}='for n,b,d in part]).repeat(self.count,1)
        y=tokens(self.s,[f'{d}*{n}='for n,b,d in part])
        assert x.shape[1]==self.e+1
        self.group(x)[1]=y
        assert torch.equal(self.group(x)[0,:,self.r+1:],y[:,self.r+1:])
        with hooks()as add:
            add(source(self.att),self.change)
            add(self.att.o_proj,self.mask,pre=True)
            for t in range(4):
                self.t=t
                scores=self.s.m(x,use_cache=False,logits_to_keep=1).logits
                u=self.group(scores[:,-1].argmax(-1))
                u[list(self.mates.values())]=u[list(self.mates)]
                x=torch.cat([x,u.flatten()[:,None]],1)
        z=self.group(x)[:,:,self.e+1:]
        assert torch.equal(z[0],z[2])
        return {k:z[j].tolist()for j,k in enumerate(self.names)},self.checks

@torch.inference_mode()
def main(bs,pilot=False):
    s=Model('q35s')
    prefix=Prefix(s)
    bank=prefix.bank(6)
    print('values',time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    worker=Trial(s,bank)
    panel=rows()
    t=torch.stack([bank[k]for k in NAMES+['prior']],dim=1).float().cpu().numpy()
    out=dict(meta=s.meta(),prefix=PREFIX,rows=panel,bs=bs,site=SITE,plans=worker.a,channels=prefix.m,
             bank=dict(index=ORDER,labels=NAMES+['prior'],packed=pack(t),shape=list(t.shape)))
    src=hashlib.sha256((ROOT/'adjacent.py').read_bytes()+(ROOT/'adjacent_plan.py').read_bytes())
    resume=Resume('adjacent',dict(out,source=src.hexdigest()),['formula','formula_plan','tap','tap_plan','fixed_input','fixed_plan','unseen_plan'])
    out.update(ids={},checks=[])
    for j in range(0,len(panel),bs):
        part=panel[j:j+bs]
        padded=part+[part[0]]*(bs-len(part))
        f=lambda:worker.run(padded)
        result,errors=f() if pilot else resume(j,f)
        for k,val in result.items():out['ids'].setdefault(k,[]).extend(val[:len(part)])
        out['checks']+=errors[:len(part)]
        if not j%(5*bs):print(j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:return
    path=DATA/'adjacent.json.gz'
    tmp=path.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(out,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)
if __name__=='__main__':main(int(sys.argv[1]),'pilot'in sys.argv)
