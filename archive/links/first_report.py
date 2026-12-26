"""Ordinary first-layer interventions and mediation through the block 16 reads."""
from gain_plan import correct
from gain_report import delta
import numpy as np

def analyze(load,table):
    out={}
    form={'M0':'M0 only','restore':'Restore M0 in target','A0':'Attention only',
          'digit':'M0 from embedding','context':'M0 from attention','isolated':'Isolated token',
          'plain':'No attention','average':'Mean attention','native_pair':'Natural H7,H8',
          'stop7':'M0, restore H7','stop8':'M0, restore H8','stop_both':'M0, restore both',
          'stop_all':'M0, restore all','read':'M0 via H7,H8 only','read7':'M0 via H7 only',
          'direct':'Direct contribution','indirect':'Remove direct'}
    for tag in ['original','new','fp32']:
        o=load('first_'+tag)
        mask=tag=='fp32'
        bs=200 if mask else 320
        assert o['bs']==bs
        if mask:
            r=load('precision','circuit')
            assert o['pairs']==r['pairs'] and o['meta']==r['meta']
            ref=dict(clean=r['arms']['single_clean'],target=r['arms']['target'],pair=r['arms']['single_edit'])
        else:
            r=load('gain')['test'if tag=='original'else'new']
            assert o['pairs']==r['cases'] and r['prefix']==o['prefix']
            ref=r['ids']
        n,b,d=np.array(o['pairs']).T
        ids=o['ids']
        assert set(ids)==set(form)|{'clean','target','sham','direct_check','replay'}
        for key,label in [('clean','clean'),('target','target'),('native_pair','pair'),('sham','clean')]:
            assert ids[key]==ref[label]
        assert all(np.shape(t)==(len(n),5)for t in ids.values())
        ok=correct(ids['clean'],n*b)&correct(ids['target'],n*d)
        result=out[tag]=dict(n=int(ok.sum()),total=len(n),arms={},errors={},paired={},controls={})
        hits={}
        for k,v in ids.items():
            h=hits[k]=correct(v,n*d)
            result['arms'][k]=dict(exact=int((ok&h).sum()),raw=int(h.sum()),base=int((ok&correct(v,n*b)).sum()),
                         leading=int((ok&(np.array(v)[:,0]==15+n*d//100)).sum()))
        for k in ['sham','direct_check','replay']:
            result['controls'][k]=int(np.any(np.array(ids['clean'])[:,:4]!=np.array(ids[k])[:,:4],1).sum())
        for k in ['read','stop_both','stop_all','direct','indirect','isolated','plain','average']:
            result['paired'][k]=delta(hits['M0'],hits[k],n,ok)
        records=o['errors']
        for k in ['att','mlp','pre','v']:
            natural,altered=np.concatenate([z[k]for z in records],1)[:,ok]
            assert all(np.isfinite(z).all()and (z>=0).all()for z in (natural,altered))
            result['errors'][k]=dict(mse=float(natural.mean()),modified=float(altered.mean()),
                               ratio=float(altered.sum()/natural.sum()))
        for k in [k for k in records[0]if k.startswith('input_')or k=='value_check']:
            y=np.concatenate([z[k]for z in records])[ok]
            result['errors'][k]=float(y.mean())
    rows=[[desc,*[out[k]['arms'][key][f]for k in out for f in ['exact','base','raw']]]for key,desc in form.items()]
    table('first',rows)
    return out
