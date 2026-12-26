"""Opposed multiplier and digit donors, with choices from development only."""
import gzip,json,sys
import torch
from runtime import Model,HERE,archive
from interchange import perform
from plans import Edit
from scoring import load,Scores,rank_heads

def tuples():
    orig=json.load(gzip.open(HERE.parent/'circuit/data/crossed.json.gz'))
    return orig['pairs']

@torch.inference_mode()
def main(key,bs):
    s=Model(key)
    if key=='q35b':
        # An independent implementation check. The opposing-donor run
        # below uses the library after the comparison has exited.
        from short_sequence import audit
        audit(s)
    dev=Scores(load(key+'_dev'))
    choice=rank_heads(dev,Scores(load(key+'_heads')))
    i=dev.select()['edge']
    site=choice[i]
    pairs=tuples()
    mapping={tuple(p[:3]):p[3:] for p in pairs}
    assert len(mapping)==len(pairs)
    def supply(queries):
        a=[(mapping[(n,b,d)][0],d) for n,b,d in queries]
        b0=[(mapping[(n,b,d)][1],b) for n,b,d in queries]
        def clean(rows):return s.batch(rows,[n*r for n,r in rows])
        return dict(A=clean(a),B=clean(b0))
    plans={'sham':[Edit(i,'v',src=0)]}
    for donor,src in [('A',3),('B',4)]:
        for label,heads in [('best',site['order'][:1]),('pair',site['order'][:2]),('value',None)]:
            plans[donor+'_'+label]=[Edit(i,'v',heads,when='E',src=src)]
        plans[donor+'_mlp']=[Edit(site['receiver'],'swap',src=src)]
    out=perform(s,[p[:3] for p in pairs],plans,bs=bs,cap=5*bs,callback=supply)
    out['donors']=[p[3:] for p in pairs]
    out['site']=i
    out['choice']=site
    archive(key+'_cross',out)
    assert out['ids']['sham']==out['ids']['reference']

if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 32)
