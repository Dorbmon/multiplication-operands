"""Offline checks of the two-input experiments, including site selection."""
import json
import numpy as np
from panel import rectangles,dev_rectangles
from scoring import load,combination,interaction,products_score,ordinary_score,conditional_check
from route_plan import plan,select,score

# M20 was identified in the original Qwen2.5 study. M17 is an exploratory
# choice from the Qwen3.5-0.8B decomposition scan. For the larger dense
# checkpoints report the receiver selected in one-operand development.
def focus(key,row):
    return 17 if key=='q35s' else row['mlp']

DENSE=('q25','q35s','q35m','q35b')

def routes(key,row):
    results={}
    for phase in ['dev','joint','left']:
        o=load(key+'_route_'+phase)
        assert o['phase']==phase and o['meta']==row['meta']
        assert o['cases']==(dev_rectangles() if phase=='dev' else rectangles())
        assert o['site']==row['selection']['full']
        if phase=='dev':
            selected=select(o)
            results['layer']=selected
            assert o['additional'] is None
        else:assert o['additional']==selected
        expected=plan(o['meta']['layers'],o['site'],o['additional'],phase=='left')
        assert json.loads(json.dumps({k:[vars(e) for e in edits] for k,edits in expected.items()}))==o['plans']
        assert all(np.shape(t)==(len(o['cases']),4) for t in o['ids'].values())
        ok,h=score(o)
        assert set(h)==set(expected)|{'B','X','Y','J','reference'}
        if phase=='dev':assert o['ids']['site']==o['ids'][f"single{o['site']}"]
        if phase=='joint':sample_mask=ok
        if phase=='left':assert np.array_equal(sample_mask,ok)
        results[phase]=dict(n=int(ok.sum()),hits={k:int((ok&v).sum()) for k,v in h.items()},
                      unfiltered={k:int(v.sum()) for k,v in h.items()},
                      paired={k:dict(gain=int((ok&v&~h['site']).sum()),loss=int((ok&~v&h['site']).sum())) for k,v in h.items()})
    return results

def attach(key,row,exists,partial):
    if not partial or exists('codes'):
        row['codes']=code_scores(key,row)
    if not partial or exists('combine'):
        t=row['combine']=combination(key)
        assert t['site']==row['selection']['full']
        assert t['site']==row['selection']['edge']
    if not partial or exists('route_left'):
        row['routes']=routes(key,row)
    if key not in DENSE:return
    site=focus(key,row)
    row['focus']=site
    if not partial or exists('interactions'):
        assert load(key+'_interactions')['meta']==row['meta']
        row['interaction']=interaction(key)
        if not partial or exists('bilinear'):
            row['products']=products_score(key)
            assert set(row['products'])==set(row['interaction']['layers'])
    if not partial or exists('ordinary'):
        row['ordinary']=ordinary_score(key)
        row['conditional']=conditional_check(key)
        a=row['conditional']
        assert (a['involved'],a['n_pairs'],a['triples'],a['comparisons'])==(1721,34436,51,117)

def save_tables(models,table,labels):
    code_tables(models,table,labels)
    rect,rect_extra,control,gate,ordinary,matched,marginal,second,dev,position,paired=[],[],[],[],[],[],[],[],[],[],[]
    for k,t in models.items():
        label=labels[k]
        if 'combine' in t:
            row=t['combine']
            r=row['arms']
            rect.append([label,row['n'],r['left']['X'],r['right']['Y'],r['joint']['goal'],
                row['events']['joint']['all_three'],*[r[h]['goal'] for h in ['pair','block','insert','add','norm']]])
            rect_extra.append([label,r['joint']['raw'],r['add']['raw'],r['norm']['raw'],
                    row['single'],*[r['joint'][h] for h in ['base','X','Y']],
                    row['events']['add']['loss'],row['events']['add']['gain']])
        if 'routes' in t:
            u=t['routes']
            a=u['dev']['hits']
            site=t['selection']['full']
            extra=u['layer']
            dev.append([label,site,extra,u['dev']['n'],a['site'],a[f'plus{extra}'],u['left']['n'],
                   *[u['left']['hits'][h] for h in ['site','plus','key_value']]])
            h=u['joint']['hits']
            second.append([label,u['joint']['n'],*[h[q] for q in ['site','second','plus','T','U','key','key_value','star','key_plus','full_attention','all_left','all_both']]])
        if 'free' in t:
            f=t['free']
            for a in ['pair-best','v-vM','rescue-suffix_post','before-after']:
                p=f['contrasts'][a]
                paired.append([label,a.replace('-',' / '),p['left'],p['gain'],p['loss'],
                     *[f'{100*x:.1f}' for x in (p['difference'],p['macro'],*p['range'])]])
        if k not in DENSE:continue
        sites=list(dict.fromkeys([t['focus'],t['mlp']]))
        for i in sites:
            x=str(i)
            if 'interaction' in t:
                a=t['interaction']
                b=a['layers'][x]
                gate.append([label,i,a['n'],a['joint'],*[b[h]['correct'] for h in ('output_sum','only_cross','input_sum','no_local','no_cross','no_gate','no_norm')]])
                if 'products' in t:
                    y=t['products'][x]
                    control.append([label,i,y['no_cross']['loss'],y['no_cross']['gain'],
                           *[y[h]['correct'] for h in ('no_left_gate','no_right_gate','matched','scramble','permuted','random')]])
                    position.append([label,i,*y['positive']['cos_cross'],
                            *[f'{v:.3f}' for v in y['stats']['cos_cross']],
                            *[f'{v:.2f}' for v in b['fraction']['cross'][:3]]])
            if 'ordinary' in t:
                p=t['ordinary']['layers'][x]
                d=p['extra']
                z=t['conditional']['layers'][x]
                ordinary.append([label,i,*[d[h] for h in ('positive','all_four','target_above_singles','target_above_base','add','mix','native')]])
                matched.append([label,i,*[f"{z[q]['macro']*100:.1f}" for q in ('add','cross','mix','native')],
                       z['cross']['ordered'],z['cross']['ties'],z['cross']['groups_pos']])
                marginal.append([label,i,*[p[h][a] for a in ('leading','long','units') for h in ['add','mix','native']]])
    for suffix,rows in [('rect',rect),('rect_raw',rect_extra),('gate',gate),('bilinear',control),('unmodified',ordinary),('matched',matched),
                        ('marginal',marginal),('route',second),('route_dev',dev),('pos',position),('sensitivity',paired)]:
        table('series_'+suffix,rows)

def code_scores(key,row):
    o=load(key+'_codes')
    assert o['cases']==rectangles() and o['meta']==row['meta']
    i=o['site']
    assert i==row['selection']['full'] and o['choice']['order'][:2]==row['heads']
    s=np.array(o['spectrum'])
    assert len(s)==9 and 0<s[0]*1e-5<s[7] and s[8]<1e-4*s[7]
    pred={k:np.asarray(y) for k,y in o['ids'].items()}
    assert np.array_equal(pred['sham'],pred['B'])
    assert set(pred)==set('B X Y J sham same_right right table_R span complement rand0 rand1 rand2 left table_L joint left_mean right_mean tables key pair'.split())
    n,b,m,d=np.array(o['cases']).T
    digits=o['meta']['digits']
    truth={h:np.asarray([[digits[int(v)] for v in str(t)]+o['meta']['nl'] for t in a]) for h,a in zip('BXYJ',[n*b,m*b,n*d,m*d])}
    hits={k:{r:(y==t).all(1) for r,t in truth.items()} for k,y in pred.items()}
    ok=np.logical_and.reduce([hits[k][k] for k in truth])
    r=dict(n=int(ok.sum()),spectrum=s.tolist(),arms={})
    for k,worlds in hits.items():
        r['arms'][k]={h:int((v&ok).sum()) for h,v in worlds.items()}
        r['arms'][k]['raw']={h:int(v.sum()) for h,v in worlds.items()}
    for pair,source,h in [('span','right','Y'),('table_R','right','Y'),('tables','joint','J'),('right_mean','joint','J')]:
        a=hits[pair][h]
        z=hits[source][h]
        r['arms'][pair].update(gain=int((ok&a&~z).sum()),loss=int((ok&~a&z).sum()))
    return r

def code_tables(data,table,labels):
    values=[]
    separate=[]
    for k,row in data.items():
        if 'codes' not in row:continue
        r=row['codes']
        h=r['arms']
        values.append([labels[k],r['n'],h['same_right']['B'],*[h[v]['Y'] for v in ['right','table_R','span','complement','rand0','rand1','rand2']]])
        separate.append([labels[k],r['n'],h['left']['X'],h['table_L']['X'],
             *[h[v]['J'] for v in ('joint','left_mean','right_mean','tables','pair','key')]])
    table('series_space',values)
    table('series_independent',separate)
