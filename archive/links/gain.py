"""Reassign or amplify a right-position value at H7 in a frozen model."""
from pathlib import Path
import json,gzip,sys,time
import torch
from gain_plan import VALUES,choose
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model, plus, Batch,metadata,archive,edit
from grid import chunks,cells,input_values,DEV
from graph import NEW
from paths import triple
from detached import TEST_GRID

def transfer(batch,value,mode,gain=None,fixed=None,center=None,unit=None,records=None):
    def patch(b,att,h,cache):
        v=cache.values[:,1,b.r].float()
        u=cache.values[:,1,b.r-2].float()
        a=att[:,7,b.r,None]
        w=att[:,8,b.r,None]
        diff=value[:,1].float()-v
        m=center[1]-v
        new=diff-m
        terms={}
        if mode=='collect':
            records[str(b.i)]=att[:,[7,8]][:,:,[b.r-3,b.r-2,b.r-1,b.r,b.r+1]].tolist()
        elif mode=='gain':terms[7]=gain*a*diff
        elif mode=='fixed':terms[7]=fixed*diff
        elif mode=='cap':terms[7]=torch.clamp(gain*a,max=1.)*diff
        elif mode=='sum':terms[7]=(a+w)*diff
        elif mode=='cap_sum':terms[7]=torch.clamp(a+w,max=1.)*diff
        elif mode in ('center7','center8','centerpair'):
            if mode!='center8':terms[7]=a*m
            if mode!='center7':terms[8]=w*m
        elif mode in ('units7','units8','unitspair'):
            if mode!='units8':terms[7]=att[:,7,b.r-2,None]*(unit-u)
            if mode!='units7':terms[8]=att[:,8,b.r-2,None]*(unit-u)
        elif mode in ('solo','boost','merge','static','mean_solo'):
            c={'solo':a,'boost':gain*a,'merge':a+w,'static':fixed,'mean_solo':gain*a}[mode]
            terms[7]=a*m+c*new
            terms[8]=w*m
        elif mode=='solo8':
            terms[7]=a*m
            terms[8]=w*diff
        else:raise KeyError(mode)
        for j,t in terms.items():h[:,j]=plus(h[:,j],t)
    return batch.run(lambda b,add:b.value_edge(add,None,collect=patch))

def native(model,means,chosen):
    # The average unit prototype uses prefixes ending in the unit and
    # contains no right digit, multiplication sign or equals sign.
    ids=torch.tensor([model.template+[15+t,15+u]for u in range(10) for t in DEV],device='cuda')
    unit=model.m.model(ids,use_cache=True).past_key_values.layers[16].values[:,1,-1].float().mean(0)
    out=dict(cases=TEST_GRID,ids={},attention={})
    for i,rows in enumerate(chunks(TEST_GRID)):
        b=Batch(model,rows)
        original=b.run()
        v=b.past.layers[16].values[:,:,b.r].clone()
        q=means[[d-1 for n,d in rows]]
        record={}
        for name in ['collect','center7','center8','centerpair','solo','solo8','boost','merge','static',
                     'mean_solo','units7','units8','unitspair']:
            y=transfer(b,q if name=='mean_solo'else v,name,
                      chosen['gain']/100,chosen['fixed']/100,means.mean(0),unit,record)
            if name=="collect":assert torch.equal(y,original)
            out['ids'].setdefault(name,[]).extend(y.tolist())
        for k,att in record.items():out['attention'].setdefault(k,[]).extend(att)
        print('native',i,time.ctime(),flush=True)
        del b
    return out

def run(s,part,means,chosen):
    b=Batch(s,[(n,q)for n,q,d in part])
    other=Batch(s,[(n,d)for n,q,d in part])
    yield 'clean',b.run()
    yield 'target',other.run()
    v=other.past.layers[16].values[:,:,b.r].clone()
    del other
    center=means.mean(0)
    yield 'pair',b.run(edit(values=v))
    yield 'H7',b.run(edit(values=v,heads=(7,)))
    if chosen is None:
        for mode in ['gain','fixed']:
            for k in VALUES:
                yield mode+str(k),transfer(b,v,mode,k/100,k/100,center)
        return
    g,f=chosen['gain']/100,chosen['fixed']/100
    for mode in ['gain','fixed','cap','sum','cap_sum','solo','solo8','boost','merge','static']:
        yield mode,transfer(b,v,mode,g,f,center)
    d=means[[d-1 for n,q,d in part]]
    wrong=means[[(z-2+3)%8+1 for n,q,z in part]]
    for label,z in [('mean',d),('wrong',wrong)]:
        yield label,transfer(b,z,'gain',g,f,center)
        yield label+'_solo',transfer(b,z,'boost',g,f,center)

@torch.inference_mode()
def main():
    s=Model()
    table=input_values(s)
    means=table[[n-10 for n in range(10,100)if n//10 in DEV and n!=23]].float().mean(0)
    chosen=None
    out=dict(meta=metadata())
    for label in ['dev','test','new']:
        rows=triple('dev'if label=='dev'else'test')
        if label=='new':s=Model(NEW)
        q=out[label]=dict(cases=rows,prefix=s.prefix,ids={})
        for j,part in enumerate(chunks(rows)):
            for k,y in run(s,part,means,chosen):q['ids'].setdefault(k,[]).extend(y.tolist())
            print(label,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        ids=q['ids']
        if label=='dev':
            out['chosen']=chosen=choose(q)
            assert ids['gain100']==ids['H7']
            print(chosen,flush=True)
        if label in ('dev','test'):
            ref=json.load(gzip.open(ROOT.parent/'circuit/data'/f'natural_{label}.json.gz'))
            for x,y in [('pair','78'),('H7','7'),('clean','clean'),('target','target')]:
                assert ids[x]==ref['arms'][y]
        if label=='test':out['native']=native(s,means,chosen)
        if label=='test':del s
    archive(ROOT/'data/gain.json.gz',out)
if __name__=='__main__':main()
