"""Repeated measures within operand triples with the same output lengths."""
import torch,sys,time
from first import ROOT,Model,archive,metadata
from factor_plan import TASKS,MIXED,edits,width_cases
from factor import compare,codebook,panel
@torch.inference_mode()
def main():
    s=Model()
    table=codebook(s)
    del s
    for k in TASKS:
        s=Model(MIXED,panel(k)['op'])
        for size in (2,3):
            if size==3 and k=='sub':continue
            rows=width_cases(size)
            ids,a,l,c=compare(s,rows,table)
            out=dict(meta=metadata(),task=k,mode=str(size),prefix=MIXED,edits=edits(),pairs=rows,
                      ids=ids,attention=a,lengths=l,cos=c,table=table.tolist())
            print(size,k,time.ctime(),flush=True)
            archive(ROOT/'data'/f'factor_{size}_{k}.json.gz',out)
        del s
if __name__=='__main__':main()
