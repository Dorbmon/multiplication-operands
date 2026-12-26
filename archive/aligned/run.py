"""Exchange contributions with zero units in position-matched control prompts."""
from pathlib import Path
import sys,time,gzip,json
import torch
from panel import panel
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,Batch,archive,metadata,plus
from grid import chunks

LAYERS=list(range(15,24))
def origin(a,b,mode):
    if mode=='iso':return a,b
    return 10*a+int(mode),b
def encode(ax,b):return (ax-1)*9+b-1

class Anchors:
    def __init__(self,m,mode):
        self.mode=mode
        self.m=m
        self.rows=[origin(a,b,mode) for a in range(1,10) for b in range(1,10)]
        batch=Batch(m,self.rows)
        self.clean=batch.run(steps=4)
        h={}
        def record(b,add):
            def store(i,x):
                if b.i==0:self.start[i]=x.clone()
                else:h.setdefault(i,[]).append(x[:,0].clone())
            for i in LAYERS:add(b.layers[i],lambda m,a,x,i=i:store(i,x))
        self.start={}
        for y in range(10):
            tokens=torch.full((81,2),15+y,device='cuda')
            batch.run(record,steps=2,teacher=tokens)
        self.later={i:torch.stack(vals) for i,vals in h.items()}

    def edit(self,donor,base,site,where='ET'):
        early=self.start[site][donor].float()-self.start[site][base].float()
        field=self.later[site]
        marker={}
        def apply(batch,add):
            if batch.i==0:
                def immediate(m,a,x):
                    y=x.clone()
                    if 'R' in where:y[:,0]=plus(x[:,0],early[:,0])
                    if 'E' in where:y[:,1]=plus(x[:,1],early[:,1])
                    return y
                add(batch.layers[site],immediate)
            elif batch.i==1 and 'T' in where:
                def later(m,a,x):
                    first=marker['token']
                    diff=field[first,donor].float()-field[first,base].float()
                    return plus(x,diff[:,None])
                def token(m,a):
                    # Only a decimal first token could still give a 3-digit
                    # target. If malformed, use index zero and count a miss.
                    t=a[0][:,0]-15
                    marker['token']=torch.where((t>=0)&(t<=9),t,0)
                add(batch.model.m.model.embed_tokens,token,pre=True)
                add(batch.layers[site],later)
        return apply

def execute(m,banks,name,selected=None):
    cases=panel(name)
    out=dict(meta=metadata(),cases=cases,selected=selected,
             bank={s:dict(rows=bank.rows,clean=bank.clean.tolist()) for s,bank in banks.items()},
             ids={},calibration={})
    sites=LAYERS if name=='dev' else [selected]
    for j,part in enumerate(chunks(cases,144)):
        pairs=[(n,b,c,d) for n,b,p,*a in part for c,d in a]
        f=Batch(m,[(n,b) for n,b,_,_ in pairs])
        iso=Batch(m,[(10*(n//10),b) for n,b,_,_ in pairs])
        orig=torch.tensor([encode(n//10,b) for n,b,c,d in pairs],device='cuda')
        src=torch.tensor([encode(c,d) for n,b,c,d in pairs],device='cuda')
        def record(k,action=None,cal=False):
            target=out['calibration'] if cal else out['ids']
            y=(iso if cal else f).run(action,steps=4)
            target.setdefault(k,[]).extend(y.tolist())
        for is_cal in [False,True]:record('clean',cal=is_cal)
        record('identity',banks['0'].edit(orig,orig,15))
        for a in sites:
            for mode in ['0','1','iso']:
                for q in ['E','ET','RE']:
                    action=banks[mode].edit(src,orig,a,q)
                    k=mode+'_'+str(a)+'_'+q
                    record(k,action)
                    if mode=='0':record(k,action,cal=True)
        if name!='dev':
            for label,mode,i,q in [('early','iso',15,'RE'),('early_zero','0',15,'RE'),
                        ('R','0',selected,'R'),('T','0',selected,'T'),('RET','0',selected,'RET')]:
                record(label,banks[mode].edit(src,orig,i,q))
        print(name,j,len(part),time.ctime(),flush=True)
    assert out['ids']['identity']==out['ids']['clean']
    archive(DATA/(name+'.json.gz'),out)
    return out

@torch.inference_mode()
def main():
    from analyze import measure
    m=Model()
    banks={s:Anchors(m,s) for s in ['0','1','iso']}
    dev=execute(m,banks,'dev')
    dev=json.load(gzip.open(DATA/'dev.json.gz'))
    chosen=measure('dev',dev)['choice']
    print('frozen block',chosen)
    for name in ['test','seen']:execute(m,banks,name,chosen)

if __name__=='__main__':main()
