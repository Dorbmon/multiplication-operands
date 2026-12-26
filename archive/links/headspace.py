"""Do two heads sharing one value carry distinct directions, or supply gain?"""
import sys,gzip,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model, Batch, plus, archive, metadata, edit
from paths import triple
from grid import chunks,input_values

def norm(x):return x.norm(dim=-1,keepdim=True)
def scalar(x,y):return (x*y).sum(-1,keepdim=True)
def rescale(x,y):return norm(y)/norm(x).clamp_min(1.e-20)

class Difference:
    def __init__(self,s,b,value,other):
        self.b=b
        self.value=value
        self.other=other
        self.w=s.layers[16].self_attn.o_proj.weight.float().reshape(896,14,64)
        self.diag={}
    def run(self,mode):
        def observe(batch,weights,h,cache):
            v=cache.values[:,1,batch.r].float()
            dv=self.value[:,1].float()-v
            a=weights[:,:,batch.r,None]
            t7,t8=[dv*a[:,i] for i in [7,8]]
            def project(t,i):return F.linear(t,self.w[:,i])
            x,y=project(t7,7),project(t8,8)
            joint=x+y
            if mode=='pair' and batch.i<=2:
                self.diag[batch.i]=dict(alpha7=a[:,7,0].tolist(),alpha8=a[:,8,0].tolist(),
                    size7=norm(x)[:,0].tolist(),size8=norm(y)[:,0].tolist(),
                    size=norm(joint)[:,0].tolist(),cos=F.cosine_similarity(x,y).tolist())
            updates={7:t7,8:t8}
            if mode=='pair':pass
            elif mode=='swap':updates={7:t8,8:t7}
            elif mode=='weight7':updates={7:t7+t8}
            elif mode=='weight8':updates={8:t7+t8}
            elif mode=='double7':updates={7:t7*2}
            elif mode=='amplitude7':updates={7:t7*rescale(x,joint)}
            elif mode=='amplitude8':updates={8:t8*rescale(y,joint)}
            elif mode=='project7':updates={7:t7*scalar(joint,x)/scalar(x,x).clamp_min(1.e-20)}
            elif mode=='project8':updates={8:t8*scalar(joint,y)/scalar(y,y).clamp_min(1.e-20)}
            elif mode=='orth8':updates={7:t7*(1-scalar(y,x)/scalar(x,x).clamp_min(1.e-20)),8:t8}
            elif mode=='orth7':updates={7:t7,8:t8*(1-scalar(x,y)/scalar(y,y).clamp_min(1.e-20))}
            elif mode.startswith('comp') or mode in ('wrong','reverse'):
                j=int(mode[4:])if mode.startswith('comp')else 8
                t=t8 if mode.startswith('comp')else (-t8 if mode=='reverse'else (self.other[:,1].float()-v)*a[:,8])
                t=t*rescale(project(t,j),y)
                assert torch.allclose(norm(project(t,j)),norm(y),atol=1e-5,rtol=1e-4)
                factor=rescale(x+project(t,j),joint)
                updates={7:t7*factor,j:t*factor}
            elif mode.startswith(('add','omit')):
                who=int(mode[-2])
                take=batch.i==int(mode[-1])
                if take==mode.startswith('omit'):del updates[who]
            else:raise KeyError(mode)
            if mode.startswith(('amplitude','comp'))or mode in ('wrong','reverse'):
                actual=sum(project(z,i) for i,z in updates.items())
                assert torch.allclose(norm(actual),norm(joint),atol=1.e-5,rtol=1.e-4)
            # The engine passes a view at the last query just before
            # projection. Use the same rounding as the natural intervention.
            for head,d in updates.items():h[:,head]=plus(h[:,head],d)
        def configure(b,add):b.value_edge(add,None,collect=observe)
        return self.b.run(configure)

@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision('highest')
    s=Model()
    ps=triple('test')
    ref=json.load(gzip.open(ROOT.parent/'circuit/data/natural_test.json.gz'))
    assert [list(p) for p in ps]==ref['pairs']
    bank=input_values(s)
    out=dict(meta=metadata(),pairs=ps,ids={},geometry={str(i):{} for i in range(3)})
    modes=['pair','swap','weight7','weight8','double7','amplitude7','amplitude8',
           'project7','project8','orth8','orth7','wrong','reverse']
    modes+=[f'comp{i}'for i in range(9,14)]
    modes+=[f'{op}{j}{i}'for j in (7,8)for op in ('add','omit')for i in range(3)]
    off=0
    for index,part in enumerate(chunks(ps)):
        n=len(part)
        b=Batch(s,[(u,b)for u,b,d in part])
        target=Batch(s,[(u,d)for u,b,d in part])
        assert target.run().tolist()==ref['arms']['target'][off:off+n]
        value=target.past.layers[16].values[:,:,target.r].clone()
        del target
        other=[(u-10,next((d+i-2)%8+2 for i in range(1,8)if (d+i-2)%8+2!=b)-1)for u,b,d in part]
        x,y=torch.tensor(other,device='cuda').T
        obj=Difference(s,b,value,bank[x,y])
        for k in modes:
            ids=obj.run(k).tolist()
            if k=='pair':assert ids==ref['arms']['78'][off:off+n]
            out['ids'].setdefault(k,[]).extend(ids)
        for i,g in obj.diag.items():
            for k,v in g.items():out['geometry'][str(i)].setdefault(k,[]).extend(v)
        del b,obj
        off+=n
        print(index,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data/headspace.json.gz',out)

if __name__=='__main__':main()
