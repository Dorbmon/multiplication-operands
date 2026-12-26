"""Use one background for all 100 ordered input pairs, removing fold cues."""
import torch
from sweep import Model,ROOT,Decoder,independent,DEV_GRID,partitions,codebooks,approximate,generate,metadata,archive
PREFIX='29*3=87\n51*6=306\n82*9=738\n'

def test(s):
    u,_=independent(s)
    v=s.bank(DEV_GRID)['v'][:,0].view(-1,9,2,64).float().mean(0)
    f=Decoder(s,DEV_GRID)
    l,v=codebooks(f,s,u,v[None],0,full=True)
    l,v=l[:,2],v[:,2]
    ids=torch.tensor(partitions(),device='cuda')
    pairs=[(x,b) for x in range(10) for b in range(10)]
    a,b=torch.tensor(pairs,device='cuda').T
    out=dict(cases=pairs,prefix=s.prefix,original=generate(f,l[a],v[b]).tolist(),predictions={},geometry={})
    for method in ['fit','loo','norm','mod2','mod5']:
        p=ids if method not in ('mod2','mod5') else ids[:1]
        mode='fit' if method=='norm' else method
        hl,lv=approximate(l,p,mode,method=='norm')
        hr,rv=approximate(v,p,mode,method=='norm')
        out['geometry'][method]=dict(left=lv.tolist(),right=rv.tolist())
        for role in ['left','right','both']:
            lu=hl if role!='right' else l.expand_as(hl)
            rb=hr if role!='left' else v.expand_as(hr)
            # Identical matrix shapes for every condition, including clean.
            y=[generate(f,ul[a],br[b]) for ul,br in zip(lu,rb)]
            out['predictions'][method+'_'+role]=torch.stack(y).tolist()
        print(s.prefix.splitlines()[0],method,torch.cuda.max_memory_allocated()/2**30,flush=True)
    return out

@torch.inference_mode()
def main():
    out=dict(meta=metadata(),partitions=partitions(),standard=test(Model()),alternate=test(Model(prefix=PREFIX)))
    archive(ROOT/'data/fixed.json.gz',out)

if __name__=='__main__':main()
