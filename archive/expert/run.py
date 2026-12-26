"""Qwen4 M32.135. Collect and intervene, with no answer tokens on input."""
import json,gzip,sys,hashlib
from plan import ROOT,DATA,EXPERT,SITE,PROMPTS,grid,new_pairs,pairs,blocks,development,variants,unpack,table
from decompose import outcomes,exchange
from tower import Tower
import torch
from runtime import Model
from batches import Resume

def archive(key,raw):
    dest=DATA/(key+'.json.gz')
    tmp=dest.with_suffix('.part')
    tmp.write_bytes(gzip.compress(json.dumps(raw,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    tmp.replace(dest)

@torch.inference_mode()
def main(bs=96,window=12,mode='original'):
    assert mode in ['pilot',*PROMPTS]
    torch.set_float32_matmul_precision('highest')
    pilot=mode=='pilot'
    s=Model('q4')
    k='original' if pilot else mode
    prefix=PROMPTS[k]
    if pilot:
        import tower
        full=grid()
        # Include the endpoints for the chosen, non-adjacent test comparisons.
        tower.grid=lambda:full[:bs]
    engine=Tower(s,bs,prefix,window)
    obs=engine.obs
    if pilot:
        import numpy as np
        a=engine.array('z')
        ids=np.random.default_rng(1847).integers(0,len(a),size=bs*3)
        rows=dict(same=a[ids],change=a[ids[::-1]],zero=np.zeros_like(a[ids]))
        res=engine.answer(ids,rows)
        print('pilot',res['ids']['change'][:10],flush=True)
        return
    original=obs if mode=='original'else table('original')['obs']
    fit=development(unpack(original['z']))
    hdr=dict(meta=s.meta(),site=SITE,expert=EXPERT,prefix=prefix,bs=bs,window=window,
             facts=grid(),contrasts=new_pairs(),ranking=fit['rank'],support=fit['support'])
    h=hashlib.sha256()
    for name in ['plan','decompose','tower','run']:h.update((ROOT/(name+'.py')).read_bytes())
    h.update(json.dumps([obs,original['z']],sort_keys=True).encode())
    def evaluate(label,index,proposals):
        stage=Resume('expert_'+mode+'_'+label,dict(hdr,sha=h.hexdigest()),['consensus','repeat','matched'])
        return engine.answer(index,proposals,stage)
    result=dict(hdr,obs=obs)
    p=pairs()
    z,g,u=[unpack(obs[q])for q in ('z','g','u')]
    result['pairs']=evaluate('pairs',p[:,0],variants(z,g,u,fit,p))
    if mode=='original':
        rect,cross=blocks()
        result['rect']=evaluate('rect',rect[:,3],outcomes(obs,rect))
        result['cross']=evaluate('cross',cross[:,0,3],exchange(obs,cross))
    archive(mode,result)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
