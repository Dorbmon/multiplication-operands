"""Record the contribution of each development left operand through newline."""
from base64 import b64encode
from pathlib import Path
import argparse
import time
import numpy as np

from cutset import Full,Errors,Bank,SHAPE,PROMPTS,development,default_weights
from settings import write,snapshot
from replay_cutset import record,digest
from upper_cpu import REV,DIGEST


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=default_weights())
    a=p.parse_args()
    dev=snapshot('cutset_dev')
    rows=development()
    assert dev['rows']==rows
    m=Full(a.weights)
    data=dict(rows=rows,sha256=DIGEST,revision=REV,layouts={})
    for tag,prefix in PROMPTS.items():
        if tag!='original':m.set_prefix(prefix)
        bank=Bank(m)
        source=bank.supply(rows)
        cost=np.zeros((4,261,24,14,16))
        collect=Errors(bank,by_case=cost)
        tokens,gaps=bank.decode(source,np.ones(SHAPE,bool),collect)
        assert np.allclose(collect.errors,cost.sum(1),atol=1e-12,rtol=1e-12)
        obs=record(tokens,gaps)
        if tag=='original':
            assert np.array_equal(collect.errors,dev['cost']) and dev['all']==obs
            assert digest(bank.right)==dev['meta']['right'] and digest(source)==dev['meta']['source']
        first=np.where(tokens==198,np.arange(4),3).min(1)
        use=np.arange(4)[:,None]<=first
        sums=(cost*use[...,None,None,None]).sum(0).reshape(29,9,24,14,16).sum(1)
        assert sums.shape==(29,24,14,16) and (sums>=0).all()
        data['layouts'][tag]=dict(ids=obs['ids'],prefix=prefix,right=digest(bank.right),mean=digest(bank.constant),
                                     total=int(use.sum()),errors=b64encode(sums.astype('<f8').tobytes()).decode('ascii'))
        print(tag,time.ctime(),use.sum(),collect.worst,flush=True)
    write('selection_stability',data)


if __name__=='__main__':main()
