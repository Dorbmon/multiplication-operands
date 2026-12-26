"""Quantize the graph response without preserving a residual at E in the three heads."""
import sys,gzip,json,time,base64,hashlib
import torch
import numpy as np
from plan import ROOT,DATA,DEV,grid,Fit,DIM
from receiver_plan import rows,READ
from receiver import Trial,Model,NEW,codebook,metadata,Resume,archive,chunks
from alphabet import centers,options

class Alphabet(Trial):
    def test(self,code):
        original=self.amplitude(self.old-self.mu)[:,0]
        predicted=self.amplitude(self.old+self.graph_shift()-self.mu)[:,0] if self.code is not None else None
        self.insert('unmodified')
        for k,x in options(code,original,predicted,self.rows).items():
            shift=self.mu+self.beta*x[:,None]-self.old
            self.insert(k,shift)
        return dict(ids={k:y.tolist()for k,y in self.data.items()},old=original.tolist(),
                    predicted=[]if predicted is None else predicted.tolist())

@torch.inference_mode()
def main():
    src=DATA/'original.json.gz'
    prev=DATA/'receiver.json.gz'
    meta=json.load(gzip.open(src))
    record=json.load(gzip.open(prev))
    vectors=np.frombuffer(base64.b64decode(meta['training']),dtype='<f4').reshape(-1,DIM).astype(float)
    fit=Fit([q for q in grid()if q[0]//10 in DEV],vectors)
    opts=centers(vectors)
    s=Model()
    book=codebook(s)
    digest=hashlib.sha256(src.read_bytes()+prev.read_bytes())
    for f in ['bits','alphabet','receiver','receiver_plan','plan','intervene']:
        digest.update((ROOT/(f+'.py')).read_bytes())
    out=dict(meta=metadata(),groups={},levels=opts,bs=100,heads=READ)
    for tag in ['original','new']:
        if tag=='new':
            del s
            s=Model(NEW)
        for kind in ['test','native']:
            key=tag+'_'+kind
            ps=rows(kind)
            spec=dict(meta=out['meta'],key=key,rows=ps,levels=opts,source=digest.hexdigest())
            stage=Resume('finite_'+key,spec,[])
            d=out['groups'][key]=dict(prefix=s.prefix,rows=ps,ids={},predicted=[],old=[])
            for i,part in enumerate(chunks(ps,100)):
                q=stage(i,lambda:Alphabet(s,fit,part,book,meta['edges']).test(opts))
                for k,y in q['ids'].items():d['ids'].setdefault(k,[]).extend(y)
                for k in ['old','predicted']:d[k]+=q[k]
                print(key,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            comp=record['groups'][key]
            assert d['ids']['clean']==comp['ids']['clean'] and d['ids']['mean']==comp['ids']['mean']
            assert d['ids']['full']==comp['ids']['absolute'if kind=='test'else 'projected']
    archive(DATA/'alphabet.json.gz',out)
if __name__=='__main__':main()
