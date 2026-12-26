"""Reproduce selected two-head projections by editing head outputs, before W."""
from pathlib import Path
import argparse
import numpy as np

from share import generate
from cutset import Full, PROMPTS
from replay_full import grid
from settings import write
from upper_cpu import default_weights, REV, DIGEST

SAMPLES = list(range(0,2510,113))
OPTIONS = ("78","78_one_common","78_one_rest","78_one_common_size","78_one_rest_size",
           "78_opposite_common_size","7_one_common","8_one_rest")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,default=default_weights())
    args = p.parse_args()
    m = Full(args.weights)
    rows = [grid()[j] for j in SAMPLES]
    checks = {}
    for tag,demo in PROMPTS.items():
        m.set_prefix(demo)
        src = m.prompt([(n,b) for n,b,d in rows])
        alt = m.prompt([(n,d) for n,b,d in rows])
        dv = alt.state["v"][:,1]-src.state["v"][:,1]
        checks[tag] = {k:generate(src,dv,k) for k in OPTIONS}
        print(tag,len(rows),len(OPTIONS),max(d["worst"] for d in checks[tag].values()),flush=True)
    write("common_check",dict(revision=REV,sha256=DIGEST,rows=rows,checks=checks,numpy=np.__version__))


if __name__=="__main__":
    main()
