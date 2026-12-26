"""Move one native response to a common recipient. Full-vocabulary two-token checks."""
import sys,time
import torch
from geometry import ROOT,DATA,grid,digits,product
from remainder_plan import ARMS,plan
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,metadata,hooks,archive
from readout import spaces

class Move:
    def __init__(self,s):
        self.s=s
        self.code=spaces(s)['digit']
        self.ix={k:j for j,k in enumerate(ARMS)}
        self.special=['readout','orthogonal','hold21','hold22','only22','no_attention']
        self.passages=['hold21','hold22','only22','no_attention']
        self.three=[0,4,6]
        self.rest=[i for i in range(14)if i not in self.three]
    def groups(self,z):
        return z.unflatten(0,(len(ARMS),self.n))
    def mlp(self,i,h):
        a=self.ix
        y=self.groups(h.clone())
        u=y[:,:,-2]
        u[a['M'+str(i)]]=u[1]
        if i==20:
            fix=u[0].float()
            shift=u[1].float()-fix
            coords=shift@self.code
            removed=coords@self.code.T
            u[a['sham']]=u[0]
            u[a['readout']]=(fix+removed).to(u.dtype)
            u[a['orthogonal']]=(u[1].float()-removed).to(u.dtype)
            for name in self.passages:u[a[name]]=u[1]
        if i==21:u[a['hold21']]=u[0]
        return y.flatten(0,1)
    def attention(self,i,args):
        a=self.ix
        y=self.groups(args[0].clone())
        g=y.unflatten(-1,(14,64))
        z=g[:,:,-2]
        if i==16:
            for tag,heads in [('H7',[7]),('H8',[8]),('pair',[7,8])]:
                z[a[tag],:,heads]=z[1,:,heads]
        if i>=21:
            u=g[:,:,-1]
            u[a['no_attention']]=u[0]
            if i==22:
                z[a['heads22'],:,self.three]=z[1,:,self.three]
                u[a['hold22'],:,self.three]=u[0,:,self.three]
                u[a['only22'],:,self.rest]=u[0,:,self.rest]
            else:u[a['only22']]=u[0]
        return (y.flatten(0,1),)
    def post(self,i,h):
        y=self.groups(h.clone())
        y[self.ix['post'+str(i)],:,-2]=y[1,:,-2]
        return y.flatten(0,1)
    def batch(self,x,pairs,t):
        self.n=len(pairs)
        left,right=torch.tensor(pairs,device='cuda').T
        tokens=x[right,:-2+t].repeat(len(ARMS),1)
        q=self.groups(tokens)
        q[1]=x[left,:-2+t]
        assert torch.equal(q[0,:,-1-t:],q[1,:,-1-t:])
        with hooks()as add:
            for j in range(16,24):
                layer=self.s.layers[j]
                add(layer.mlp,lambda m,r,h,j=j:self.mlp(j,h))
                if j in (16,20,22):add(layer,lambda m,r,h,j=j:self.post(j,h))
                if j==16 or j>=21:add(layer.self_attn.o_proj,lambda m,r,j=j:self.attention(j,r),pre=True)
            y=self.groups(self.s.m(tokens,use_cache=False,logits_to_keep=2).logits)
        assert torch.equal(y[0],y[2])
        for name in ['no_attention','M23','post22']:
            # Post-22 can be read by attention at block 23. Only the other
            # two cuts eliminate every path from this response to the next.
            if name!='post22':assert torch.equal(y[0,:,1],y[self.ix[name],:,1])
        for name in ['no_attention','only22','hold22']:
            assert torch.equal(y[self.ix['M20'],:,0],y[self.ix[name],:,0])
        return y.argmax(-1).transpose(0,1).tolist(),y[:,:,:,15:25].transpose(0,1).tolist()

@torch.inference_mode()
def main(bs):
    s=Model()
    r=grid()
    answer=torch.tensor(digits(product(r))+15,device='cuda')
    x=torch.cat([s.encode(r),answer],-1)
    base=torch.cat([s.m(t,use_cache=False,logits_to_keep=4).logits.argmax(-1)for t in x.split(48)])
    worker=Move(s)
    out=dict(meta=metadata(),rows=r,bs=bs,prefix=s.prefix,clean=base.tolist(),arms=ARMS,queries=[])
    for t in range(2):
        pairs=plan(t)
        q=dict(pairs=pairs,ids=[],scores=[])
        for j in range(0,len(pairs),bs):
            part=pairs[j:j+bs]
            padded=part+[part[0]]*(bs-len(part))
            y,z=worker.batch(x,padded,t)
            q['ids']+=y[:len(part)]
            q['scores']+=z[:len(part)]
            if j%(bs*10)==0:print(t,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        out['queries'].append(q)
    archive(DATA/'remainder.json.gz',out)
if __name__=='__main__':main(int(sys.argv[1]))
