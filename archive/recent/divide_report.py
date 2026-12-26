"""Audit the test of different multipliers for the two decimal terms."""
from divide_plan import SITES,choose,plans,cases,scores,load

def report(k,r,exists,partial):
    out={}
    for stage in ['dev','test']:
        if partial and not exists('divide_'+stage):continue
        o=load(k+'_divide_'+stage)
        assert o['meta']==r['meta'] and o['stage']==stage and o['sites']==list(SITES[k])
        assert SITES[k][0]==r['selection']['full']
        if k!='q25':assert SITES[k][1]==r['mlp']
        assert o['cases']==cases(stage)
        if stage=='dev':
            assert o['masks']==list(range(16)) and o['selected'] is None
            out['selected']=chosen=choose(o)
        else:
            assert o['masks']==sorted({chosen,0,3,12,15}) and o['selected']==chosen
        assert o['plans']==plans(o['masks'])
        out[stage]=scores(o)
    return out

def save(measures,table,labels):
    cells=[]
    for k,r in measures.items():
        o=r.get('division',{})
        if 'test' not in o:continue
        m=o['selected']
        d=o['dev']
        t=o['test']
        sel=t['masks'][str(m)]
        code=''.join(str((m>>j)&1)for j in range(4))
        cells.append([labels[k],code,d['eligible'],d['masks'][str(m)]['joint'],t['eligible'],t['both'],
            sel['high'],sel['low'],sel['joint'],sel['two'],t['shared'],sel['shared'],t['masks']['15']['joint']])
    table('series_divide',cells)
