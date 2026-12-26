"""Generalization across units when estimating which lag-one channels matter."""
import sys,time
import torch
from attribution import Measure,Model,archive,Taps,pack,errors
from unseen_plan import FOLDS,train,rows_for,masks
from batches import Resume

def main(grad_bs,bs):
    s=Model('q35s')
    with torch.no_grad():t=Taps(s)
    exp=Measure(s,t)
    out=dict(meta=s.meta(),gradient_batch=grad_bs,bs=bs,site=exp.site,offsets=exp.offsets,
             width=exp.width,folds={})
    resume=Resume('q35s_unseen',out,['unseen','unseen_plan','attribution','attribution_plan','tap','tap_plan','inside','inside_plan','route_parts'])
    def trial(unit):
        gs={}
        for few,label in [(False,'all'),(True,'few')]:
            gs[label]=exp.gradient(grad_bs,train(unit,few))
        spec=masks(gs['all'].mean(0),gs['few'].mean(0),exp.offsets)
        rows=rows_for(unit)
        arr=exp.predict(rows,spec,bs)
        print(unit,errors(arr),time.ctime(),flush=True)
        return dict(labels=list(spec),train=train(unit),small=train(unit,True),rows=rows,
                   gradients={k:v.tolist()for k,v in gs.items()},packed=pack(arr),shape=list(arr.shape))
    for u in FOLDS:out['folds'][u]=resume(u,lambda:trial(u))
    archive('q35s_unseen',out)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
