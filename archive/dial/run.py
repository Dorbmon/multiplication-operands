"""Intervene at one query, keeping earlier votes and the residual skip intact."""
import sys
import time
import hashlib
import numpy as np
import torch
from geometry import ROOT,DATA,grid,product,digits,development,arms,hypotheses,fit
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,metadata,archive,hooks

def save(path,**fields):
    tmp=path.with_suffix('.part')
    with tmp.open('wb')as f:np.savez_compressed(f,**fields)
    tmp.replace(path)
def prefill(s,rows,bs):
    p=product(rows)
    hidden=[]
    writes=[]
    skip=[]
    ids=[]
    context={}
    def hsave(lt,z):
        lt.append(z.detach().clone())
    def first(a,kw):
        mask=kw.get('attention_mask')
        if mask is not None:
            assert mask.ndim==4 and torch.equal(mask,mask[:1].expand_as(mask))
            context['mask']=mask[:1].clone()
        else:context['mask']=None
        co,si=kw['position_embeddings']
        context['rope']=(co[:1].clone(),si[:1].clone())
    with hooks()as add:
        layer=s.layers[20]
        add(layer.post_attention_layernorm,lambda m,a:hsave(skip,a[0][:,-4:-1]),pre=True)
        add(layer.mlp,lambda m,a,h:hsave(writes,h[:,-4:-1]))
        add(layer,lambda m,a,h:hsave(hidden,h))
        add(s.layers[21],lambda m,a,k:first(a,k),pre=True,with_kwargs=True)
        for j in range(0,len(rows),bs):
            x=s.encode(rows[j:j+bs])
            ans=torch.tensor(digits(p[j:j+bs])+15,device='cuda')
            y=s.m(torch.cat((x,ans),1),use_cache=False,logits_to_keep=4).logits
            ids.append(y.argmax(-1))
    z,w,v,ref=map(torch.cat,[hidden,writes,skip,ids])
    assert torch.equal(z[:,-4:-1],w+v)
    U=s.m.lm_head.weight[15:25].float()*s.m.model.norm.weight.float()
    U-=U.mean(0)
    return z,w,v,ref,U,context

def replay(s,z,pos,context):
    rope=context['rope']
    mask=context['mask']
    if mask is not None:mask=mask.expand(z.size(0),-1,-1,-1)
    for layer in s.layers[21:]:
        z=layer(z,position_embeddings=rope,attention_mask=mask)
    return s.m.lm_head(s.m.model.norm(z[:,pos-4])).argmax(-1)

@torch.inference_mode()
def main(bs=6,pilot=False):
    s=Model()
    rows=grid()
    train=development(rows)
    test=np.where(~train)[0]
    p=product(rows)
    z,w,v,ref,U,rope=prefill(s,rows,48)
    print('prefill',len(rows),len(test),time.ctime(),flush=True)
    V=w.float().cpu().numpy().astype(np.float64)
    W=U.cpu().numpy().astype(np.float64)
    plan=arms()
    a=len(plan)
    output=dict(meta=metadata(),rows=rows,bs=bs,development=train.tolist(),ids=ref.tolist(),
                plan=plan,changes=[],errors=[],prefix=s.prefix)
    for t in range(3):
        responses={n:fit(train,V[:,t],W,p,t,n)for n in hypotheses()}
        def tensor(x):return torch.tensor(x,dtype=torch.float32,device='cuda')
        bank={n:(tensor(mu),{o:(tensor(X),tensor(Y))for o,(X,Y) in shifts.items()}) for n,(mu,_,shifts)in responses.items()}
        ids=[]
        for j in range(0,len(test),bs):
            part=test[j:j+bs]
            ix=torch.tensor(np.resize(part,bs),device='cuda')
            old=w[ix,t].float()
            edited=[w[ix,t]]
            for name,amount in plan[1:]:
                mean,values=bank[name]
                first,last=values[amount]
                shift=((old-mean)@first)@last
                edited.append((old+shift).to(w.dtype))
            updated=torch.stack(edited)
            y=z[ix].repeat(a,1,1)
            y[:,t-4]=(updated+v[ix,t].unsqueeze(0)).flatten(0,1)
            pred=replay(s,y,t,rope).view(a,bs)
            assert torch.equal(pred[0],pred[1])
            ids.append(pred.T[:len(part)].tolist())
            if j%(bs*12)==0:print(t,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:return
        y=np.concatenate(ids)
        diff=(y[:,0]!=ref[test,t].cpu().numpy())
        output['errors'].append(int(diff.sum()))
        output['changes'].append(y.tolist())
    print('identity differences by position',output['errors'],flush=True)
    path=DATA/'ordinary.npz'
    save(path,write=V.astype('<f4'),readout=W.astype('<f4'))
    output['features']=hashlib.sha256(path.read_bytes()).hexdigest()
    archive(DATA/'predictions.json.gz',output)
if __name__=='__main__':main(int(sys.argv[1]),'pilot'in sys.argv)
