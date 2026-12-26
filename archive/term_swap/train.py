"""Fit orthogonal interventions on ordinary cases and hold out whole answer prefixes."""
from pathlib import Path
import time,sys,os,json,gzip,hashlib,base64
import torch
import torch.nn.functional as F
from protocol import ROOT,train_sites,fold_ids,select,SITE,FOLDS,STEPS,SEED,RANK,BATCH,facts,labels
from bridge import model_for
DATA=ROOT/'data'
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def save(path,data):
    path.parent.mkdir(exist_ok=True)
    new=path.with_suffix('.part')
    new.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    new.replace(path)
def tagged(key,item):return DATA/(key+'_'+item+'.json.gz')
def long(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
def encode(v):
    x=v.detach().float().cpu().numpy().astype('<f4')
    return base64.b64encode(x.tobytes()).decode()
def ortho(raw):
    a=raw.T@raw
    t,err=torch.linalg.cholesky_ex(a)
    return torch.linalg.solve_triangular(t,raw.T,upper=False).T.contiguous()
def goals(m,rows,offset):
    t=long([labels(m.rows[i],m.rows[j],offset)[1:]for i,j in rows])
    return t%10

def run(m,ix,site,q,full=False):
    a,b=ix.T
    x=m.bank[site].index_select(0,a)
    delta=m.bank[site].index_select(0,b)-x
    left,right=((delta@v)@v.T for v in q.chunk(2,1))
    z=torch.stack([x+left,x+right,x+left+right],1)
    out=m.logits(z.flatten(0,1),a.repeat_interleave(3),site,full)
    return out.unflatten(0,(-1,3))

@torch.no_grad()
def predict(m,ix,site,q):
    return torch.cat([run(m,part,site,q,True) for part in ix.split(BATCH)])
@torch.no_grad()
def whole(m,ix,site):
    return torch.cat([m.logits(m.bank[site][p[:,1]],p[:,0],site,True) for p in ix.split(BATCH*3)])
def fit(m,rows,site,offset,pilot):
    ix=long(rows)
    target=goals(m,rows,offset)
    good=m.ok[ix].all(1)
    idx=ix[good]
    y=target[good]
    gen=torch.Generator(device='cuda').manual_seed(SEED)
    width=m.bank[site].size(-1)
    x=torch.randn(width,2*RANK,device='cuda',generator=gen)*width**-.5
    before=ortho(x)
    opt=torch.optim.Adam([x.requires_grad_(True)],lr=.009)
    trace=[]
    for j in range(2 if pilot else STEPS):
        opt.zero_grad(set_to_none=True)
        sel=torch.randint(len(idx),(BATCH,),device='cuda',generator=gen)
        z=run(m,idx[sel],site,ortho(x))
        loss=F.cross_entropy(z.flatten(0,1),y[sel].flatten())
        if j%24==0 or j==STEPS-1:trace.append([j,loss.item(),(z.argmax(-1)==y[sel]).sum(0).tolist()])
        loss.backward()
        opt.step()
        if j==3*STEPS//4:opt.param_groups[0]['lr']*=.2
    q=ortho(x.detach())
    assert torch.allclose(q.T@q,torch.eye(RANK*2,device='cuda'),atol=6e-6)
    return q,before,trace

def evaluate(m,groups,site,offset,pilot):
    q,before,trace=fit(m,groups['train'],site,offset,pilot)
    out=dict(site=site,offset=offset,basis=encode(q),trace=trace,ids={},random={},entire={})
    for label,rows in groups.items():
        ix=long(rows[:BATCH]if pilot else rows)
        y=predict(m,ix,site,q)
        out['ids'][label]=y.tolist()
        if label=='train':
            t=goals(m,rows,offset)[:len(ix)]
            out['counts']=((y==t+15)&m.ok[ix].all(1)[:,None]).sum(0).tolist()
        elif offset==0:
            out['random'][label]=predict(m,ix,site,before).tolist()
            out['entire'][label]=whole(m,ix,site).tolist()
    return out

def main(key,pilot=False):
    torch.set_float32_matmul_precision('highest')
    m=model_for(key)
    assert m.rows==facts() and set(m.bank)==set(train_sites(key))
    meta=dict(meta=m.meta,key=key,folds=fold_ids(),facts=m.rows,clean=m.clean.tolist(),prefix=m.prefix.tolist(),
            valid=m.ok.tolist(),width=m.bank[24].size(-1),steps=STEPS,rank=RANK,seed=SEED,batch=BATCH)
    bank_sha=hashlib.sha256()
    for site,x in m.bank.items():bank_sha.update(x.cpu().numpy().tobytes())
    meta['bank_hash']=bank_sha.hexdigest()
    source=hashlib.sha256()
    for path in [ROOT/'train.py',ROOT/'protocol.py',ROOT/'bridge.py',ROOT.parent/'decomposition'/'panel.py']:
        source.update(path.read_bytes())
    resume=os.getenv('TRIAL_CACHE')
    sha=hashlib.sha256(source.digest()+json.dumps(meta,sort_keys=True).encode()).hexdigest()
    old=tagged(key,'terms')
    out=dict(meta,experiments={})
    if not pilot:
        raw={str(i):base64.b64encode(v.to(torch.bfloat16).view(torch.int16).cpu().numpy().astype('<i2').tobytes()).decode() for i,v in m.bank.items()}
        save(tagged(key,'tens'),dict(bank=raw,bank_hash=meta['bank_hash']))
    for fold in FOLDS:
        groups=select(fold)
        stage=dict(groups=groups,results={})
        out['experiments'][fold]=stage
        def do(i,r):
            k=f'{i}_{r}'
            if resume and not pilot:
                path=Path(resume)/('terms_'+key)/sha/(str(fold)+'_'+k+'.json.gz')
                path.parent.mkdir(exist_ok=True,parents=True)
                if path.exists():
                    stage['results'][k]=read(path)
                    return
            z=evaluate(m,groups,i,r,pilot)
            print(key,fold,k,z['counts'],time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:return
            stage['results'][k]=z
            if resume:save(path,z)
        for i in [SITE[key]]+[j for j in train_sites(key)if j!=SITE[key]]:
            do(i,0)
            if pilot:return
        chosen=max(train_sites(key),key=lambda i:sum(stage['results'][str(i)+'_0']['counts'][:2]))
        stage['choice']=chosen
        for i in sorted({chosen,SITE[key]}):do(i,1)
    save(old,out)

if __name__=='__main__':main(sys.argv[1],'pilot'in sys.argv)
