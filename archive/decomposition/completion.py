"""Apply the selected projections through a separate live forward and decode."""
import numpy as np
import json,gzip
import torch
from exchange import Frozen,DATA,archive,onehot,metadata
from engine import Batch
from panel import cases,facts
from grid import chunks

@torch.no_grad()
def forward(model,keys,q,site):
    i,j=onehot(keys).T
    rows=[model.rows[a] for a,b in keys]
    b=Batch(model.s,rows)
    other=model.bank[site][j]
    y={}
    def capture(mode):
        def config(b,add):
            if b.i!=1:return
            def patch(m,a):
                h=a[0]
                x=h[:,0].float()
                if mode=='full':return (other[:,None].to(h.dtype),)
                basis=dict(T=q[:,:8],K=q[:,8:],both=q)[mode]
                edit=((other-x)@basis)@basis.T
                return ((x+edit)[:,None].to(h.dtype),)
            add(b.layers[site],patch,pre=True)
        return config
    y['clean']=b.run(steps=4).tolist()
    for k in ['T','K','both','full']:
        y[k]=b.run(capture(k),steps=4).tolist()
    return y

def run():
    torch.set_float32_matmul_precision('highest')
    model=Frozen()
    primary=json.load(gzip.open(DATA/'exchange.json.gz'))
    assert primary['clean']==model.clean.tolist()
    assert primary['selected'][0]==19
    bases=np.load(DATA/'robust.npz')
    data=dict(meta=metadata(),results={})
    for name in ['tens','units','rhs','high','low','equation']:
        assert name+'_760_8_0' in bases
        pairs=cases(False,name)
        q=torch.tensor(bases[name+'_760_8_0'],device='cuda')
        ids={}
        for part in chunks(pairs,320):
            for k,arr in forward(model,part,q,19).items():
                ids.setdefault(k,[]).extend(arr)
        data['results'][name]=dict(pairs=pairs,ids=ids)
        print(name,len(pairs),flush=True)
    archive(DATA/'completion.json.gz',data)
if __name__=='__main__':run()
