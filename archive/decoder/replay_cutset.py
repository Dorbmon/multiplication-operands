"""Fit answer-blind input restrictions on development and evaluate fixed choices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from cutset import Bank,Errors,Full,SHAPE,PROMPTS,development,default_weights,solve,plans
from settings import test,write,snapshot
from upper_cpu import REV,DIGEST


def digest(a):
    return hashlib.sha256(a.astype('<f4',copy=False).tobytes()).hexdigest()


def record(ids,gap):
    assert np.isfinite(gap).all() and (gap>=0).all()
    return dict(ids=ids.tolist(),gap=gap.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',choices=['dev',*PROMPTS],nargs='+')
    p.add_argument('--weights',type=Path,default=default_weights())
    a=p.parse_args()
    assert 'dev' not in a.runs or a.runs[0]=='dev'
    start=time.monotonic()
    stamp=lambda:print(time.ctime(),round(time.monotonic()-start,2),flush=True)
    model=Full(a.weights)
    bank=None
    for tag in a.runs:
        dev=tag=='dev'
        rows=development() if dev else test()
        prefix=PROMPTS['original' if dev else tag]
        if bank is None or tag=='new':
            if tag=='new':model.set_prefix(prefix)
            bank=Bank(model)
        source=bank.supply(rows)
        meta=dict(tag=tag,prefix=prefix,revision=REV,sha256=DIGEST,numpy=np.__version__,
                  threads=os.environ.get('OPENBLAS_NUM_THREADS'),right=digest(bank.right),
                  mean=digest(bank.constant),source=digest(source))
        out=dict(rows=rows,meta=meta)
        print(tag,'prefixes complete',flush=True)
        stamp()
        if dev:
            c=Errors(bank)
            out['all']=record(*bank.decode(source,np.ones(SHAPE,bool),c))
            assert (c.seen==len(rows)).all()
            scores,budgets,choices=solve(c.errors.sum(0))
            out.update(cost=c.errors.tolist(),checks=c.seen.tolist(),worst=c.worst,
                       opt=scores.tolist(),budgets=budgets,choices=choices)
            print('budgets',budgets,flush=True)
        else:
            setup=snapshot('cutset_dev')
            if tag=='original':
                assert all(meta[k]==setup['meta'][k] for k in ('mean','right'))
            opts=plans(setup['choices'])
            out.update(choices=setup['choices'],results={})
            used={}
            # No top tokens, ordinary runs or arithmetic labels enter an
            # input restriction. Cache identical masks only within a layout.
            for name,z in opts.items():
                key=z.tobytes()
                if key not in used:used[key]=record(*bank.decode(source,z))
                out['results'][name]=used[key]
                print(tag,name,z.sum(),len(used),end=' ')
                stamp()
            # Check the full model independently, after generation for every
            # restricted setting. A full run never supplies inputs above.
            out['native']=record(*model.prompt(rows).run())
        write('cutset_'+tag,out)
        stamp()


if __name__=='__main__':main()
