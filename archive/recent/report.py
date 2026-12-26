"""Reconstruct selection and all counts from archived token IDs. CPU only."""
import tap_report
import attribution_report
import unseen_report
import formula_report
import depth_figure
import initial_report
import parts_report
import inside_report
import left_report
from pathlib import Path
import sys,json,gzip
import numpy as np
from checkpoints import MODELS,PREFIX
from panel import sample
import fixed_report,group_report,divide_report,rect_report,repeat_report,cache_report,product_report,exchange_report
from plans import scan,heads,test,Edit
from scoring import load,Scores,rank_heads,directly,cross_score,paired
ROOT=Path(__file__).resolve().parent
TITLES={'q25':'Qwen2.5-0.5B','q35s':'Qwen3.5-0.8B','q35m':'Qwen3.5-4B',
        'q35b':'Qwen3.5-9B-Base','g4':'Gemma 4 12B IT','q4':'Qwen4-35B-A3B'}
SHORT={'q25':'2.5 / 0.5B','q35s':'3.5 / 0.8B','q35m':'3.5 / 4B',
        'q35b':'3.5 / 9B','g4':'G4 / 12B','q4':'4 / 35B'}
def json_value(v):return json.loads(json.dumps(v))
def expect_plan(o,plans):
    assert o['plans']==json_value({k:[vars(e) for e in a] for k,a in plans.items()})
def check_metadata(key,o):
    m=o['meta']
    assert (m['name'],m['revision'])==MODELS[key]
    assert m['prefix']==PREFIX and m['dtype']=='bfloat16'
    assert m['bos']==([2] if key=='g4' else [])
    assert len(m['nl'])==1 and len(set(m['digits']+m['nl']))==11
    if 'heads' in o:assert len(o['heads'])==len(m['layers'])
    return m
def score_panel(key,stage):
    s=Scores(load(key+'_'+stage))
    o=s.o
    check_metadata(key,o)
    nd=len(s.n)
    assert o['pairs']==json_value(sample('test' if stage=='test' else 'dev'))
    assert all(s.native_first)
    for name,y in o['ids'].items():
        assert np.shape(y)==(nd,4)
        assert np.shape(o['digit_logits'][name])==(nd,10)
        assert np.isfinite(o['digit_logits'][name]).all()
        if name=='identity' or name.startswith('sham'):
            assert y==o['ids']['reference'],(key,stage,name)
    return s
def ntrue(y):return int(np.count_nonzero(y))
def compare(y,x,ok,left):
    delta=(y.astype(int)-x.astype(int))[ok]
    uniq,ix=np.unique(left[ok],return_inverse=True)
    a=np.bincount(ix,weights=delta)
    b=np.bincount(ix)
    draws=np.random.default_rng(716).integers(len(b),size=(10000,len(b)))
    sensitivity=a[draws].sum(1)/b[draws].sum(1)
    return dict(gain=ntrue(delta==1),loss=ntrue(delta==-1),both=ntrue(ok&x&y),
            macro=float(np.mean(a/b)),difference=float(delta.mean()),
            range=np.quantile(sensitivity,[.025,.975]).tolist(),left=len(b))
def background(o, result):
    """Within each recipient compare the early value change with and without Delay."""
    def exact(seq, integer):
        want = [o['meta']['digits'][int(d)] for d in str(integer)] + o['meta']['nl']
        return seq[:len(want)] == want
    answers = {tuple(f): exact(t, f[0] * f[1]) for f, t in zip(o['facts'], o['isolated'], strict=True)}
    n, eligible = [], []
    successes = {k: [] for k in ('before', 'after', 'delay', 'rescue', 'restore', 'edge', 'donor')}
    arms = o['arms']
    for j, case in enumerate(o['cases']):
        m, b = case['base']
        n.append(m)
        wanted = [m * d for c, d in case['donors']]
        assert len(set(wanted)) == 2
        keep = all(answers[tuple(f)] for f in [case['local'], *case['donors']])
        keep &= all(exact(arms['clean'][2*j+t], m*b) for t in (0,1))
        eligible.append(keep)
        for k in successes:
            successes[k].append(all(exact(arms[k][2*j+t], wanted[t]) for t in (0,1)))
    ok, left = np.array(eligible), np.array(n)
    assert ok.sum()==result['n']
    x = {k: np.array(v) for k, v in successes.items()}
    assert all((v&ok).sum()==result['arms'][k]['M'] for k,v in x.items())
    return {
        'add_delay': compare(x['rescue'], x['edge'], ok, left),
        'add_value': compare(x['rescue'], x['delay'], ok, left),
        'both_required': ntrue(ok & x['rescue'] & ~x['edge'] & ~x['delay']),
        'before_and_both_required': ntrue(ok & x['before'] & x['rescue'] & ~x['edge'] & ~x['delay']),
        'post_not_delay': ntrue(ok & x['after'] & ~x['delay']),
    }


def background_table(data):
    rows = []
    for k,item in data.items():
        p = item['paired']
        t, a = p['background'],p['arms']
        m = t['add_delay']
        rows.append([SHORT[k],p['n'],m['left'],a['donor']['M'],a['edge']['M'],a['delay']['M'],
                     a['rescue']['M'],t['both_required'],t['before_and_both_required'],
                     m['gain'],m['loss'],*[f"{100*v:.1f}" for v in [m['difference'],*m['range']]]])
    table('series_background',rows)


def measure(key,partial=False):
    dev=score_panel(key,'dev')
    hs=score_panel(key,'heads')
    ts=score_panel(key,'test')
    selected=rank_heads(dev,hs)
    expect_plan(dev.o,scan(dev.levels))
    expect_plan(hs.o,heads(dev))
    expect_plan(ts.o,test(dev,selected))
    assert ts.o['selection']==json_value(selected)
    for k in ('clean','reference','target'):
        assert hs.o['ids'][k]==dev.o['ids'][k]
    selection=dev.select()
    i,j=selection['edge'],selection['split']
    pair=selected[i]['order'][:2]
    mlp=selected[i]['receiver']
    assert dev.o['ids']['v'+str(i)]==hs.o['ids']['full'+str(i)]
    meta=dev.o['meta']
    out=dict(meta=meta,selection=selection,heads=pair,mlp=mlp,L=dev.levels,
            development=dict(total=len(dev.n),eligible=ntrue(dev.ok),all={k:dev.count(k) for k in dev.hits},
                heads={k:hs.count(k) for k in hs.hits},margins={k:dev.rank(k)[1] for k in dev.hits}),
            candidate=dict(total=len(ts.n),eligible=ntrue(ts.ok),arms={k:ts.count(k) for k in ts.hits},
                    preserve_first={k:ntrue(ts.ok&np.equal(np.asarray(ids)[:,0],ts.base[:,0])) for k,ids in ts.o['ids'].items()}))
    def exists(stage):return (ROOT/'data'/(key+'_'+stage+'.json.gz')).exists()
    if not partial or exists('free'):
        f=load(key+'_free')
        assert check_metadata(key,f)==meta
        assert f['site']==i and f['split']==j and f['receiver']==mlp
        assert f['selected']==json_value(selected)
        raw={k:np.array(v) for k,v in f['ids'].items()}
        assert len(raw)==16 and all(y.shape==(200,4) for y in raw.values())
        if key=="q35b" and (not partial or exists("short")):
            ab=load("q35b_short")
            assert ab["meta"]==f["meta"] and ab["bs"]==f["bs"]==8
            assert [v["start"] for v in ab["results"]]==[0,96,192]
            for part in ab["results"]:
                j=part["start"]
                assert part["ids"]=={k:v[j:j+8] for k,v in f["ids"].items()}
            assert ab["calls"]==288 and len(ab["shapes"])==4
            assert ab["shapes"]==[[[184,t,16,128],[184,t,32,128]] for t in range(22,26)]
            assert ab["elements"]==sum(int(np.prod(t[1])) for t in ab["shapes"])*24*3
            out["short"]={key:ab[key] for key in ("calls","shapes","elements")}
        hits={k:(y==ts.goal).all(1) for k,y in raw.items()}
        ok=(raw['clean']==ts.base).all(1)&hits['target']
        out['free']=r=directly(key)
        assert r['n']==ntrue(ok)
        r['base_correct']=ntrue((raw['clean']==ts.base).all(1))
        r['left']=len(set(ts.n[ok]))
        r['same_decisions']=sum(v['same'] for v in r['arms'].values())
        r['first_match']=ntrue((raw['target'][:,0]==raw['suffix_post'][:,0])&ok)
        r['contrasts']={a+'-'+b:compare(hits[a],hits[b],ok,ts.n) for a,b in [('before','after'),('pair','best'),('pair','v'),
                ('v','vM'),('rescue','suffix_post'),('v','vE')]}
        out['free']['mask']=np.flatnonzero(ok).tolist()
    if not partial or exists('cross'):
        o=load(key+'_cross')
        assert check_metadata(key,o)==meta
        with gzip.open(ROOT.parent/'circuit/data/crossed.json.gz') as f:ch=json.load(f)['pairs']
        assert o['pairs']==[p[:3] for p in ch] and o['donors']==[p[3:] for p in ch]
        assert o['site']==i and o['choice']==selected[i] and len(ch)==606
        plans={'sham':[Edit(i,'v',src=0)]}
        for d,src in [('A',3),('B',4)]:
            for role,hh in [('best',pair[:1]),('pair',pair),('value',None)]:
                plans[d+'_'+role]=[Edit(i,'v',hh,'E',src)]
            plans[d+'_mlp']=[Edit(mlp,'swap',src=src)]
        expect_plan(o,plans)
        out['cross']=cross_score(key)
    if not partial or exists('paired'):
        o=load(key+'_paired')
        assert check_metadata(key,o)==meta and o['site']==selection['full']
        assert o['cases']==json.loads((ROOT.parent/'extension/0_mul.json').read_text())['cases']
        assert len(o['facts'])==len(o['isolated'])==81 and len(o['cases'])==160
        assert all(np.shape(v)==(320,4) for v in o['arms'].values())
        out['paired']=paired(key)
        out['paired']['background']=background(o,out['paired'])
    if key=='g4':
        q=load('g4_validation')
        assert q['tower_max_error']==0 and q['reference']==q['text'] and len(q['text'])==10
        assert q['masked_error']==0 and q['max_error']>=0
        assert q['mask_shapes']=={k:[10,1,26,26]for k in ('full_attention','sliding_attention')}
        assert np.shape(q['reference'])==(10,4)
        out['text_control']={k:q[k] for k in ['max_error','tower_max_error','masked_error','mask_shapes']}
    if key=='q4' and not partial:
        assert meta['experts']=='fixed_groups'
        out['text_control']={}
        for source in ['q4_vendor_validation','q4_validation']:
            q=load(source)
            assert q['equal_logits'] and q['reference']==q['text'] and q['max_error']==0
            assert len(q['reference'])==10 and q['table_boundary_rows']==256 and not q['mismatched_buffers']
            out['text_control'][source]=q['max_error']
    if key=='q4':
        out['localization']=group_report.report(out,partial)
        out['kernel']=group_report.control(meta,partial)
    if not partial or exists('initial'):out['initial']=initial_report.measure(key,out)
    if not partial or exists("entrance"):out["entrance"]=initial_report.measure(key,out,True)
    if key in divide_report.SITES:
        out['division']=divide_report.report(key,out,exists,partial)
        if not partial or exists('fixed'):out['fixed']=fixed_report.measure(key,out)
        if not partial or exists('left'):out['left']=left_report.measure(key,out)
        if not partial or exists('inside'):out['inside']=inside_report.measure(key,out)
        if key!='q25':
            if not partial or exists('routes_inside'):out['route_parts']=parts_report.measure(key,out)
            if not partial or exists('routes_answer'):out['route_answers']=parts_report.score(key,out)
            out["tap"]=tap_report.measure(key,out,partial,exists)
            if key=="q35s"and (not partial or exists("attribution")):out["attribution"]=attribution_report.measure(key,out,exists,partial)
            if key=="q35s"and (not partial or exists("unseen")):out["unseen"]=unseen_report.measure(key,out,exists,partial)
            if not partial or exists("formula"):out["formula"]=formula_report.measure(key,out)
    rect_report.attach(key,out,exists,partial)
    out['cache']=cache_report.measure(key,out,partial,exists)
    if key in ('q35m','q35b'):
        for phase in ['original','extra']:
            if not partial or exists('repeat_'+phase):
                out.setdefault('repeat',{})[phase]=repeat_report.measure(key,out,phase)
    product_report.attach(key,out,partial,exists)
    exchange_report.attach(key,out,partial,exists)
    return out

def common(measures):
    keys=list(measures)
    mask=sorted(set.intersection(*[set(v['free']['mask']) for v in measures.values()]))
    result=dict(n=len(mask),keys=keys,models={})
    for k in keys:
        f=load(k+'_free')
        target=Scores(load(k+'_test')).goal
        ok={key:np.equal(x,target).all(1) for key,x in f['ids'].items()}
        result['models'][k]={arm:ntrue(y[mask]) for arm,y in ok.items()}
    return result

def table(name,rows):
    (ROOT.parent/'tables'/(name+'.tex')).write_text(''.join(' & '.join(str(x) for x in r)+r' \\'+'\n' for r in rows))

def tables(data):
    group_report.save(data,table)
    divide_report.save(data,table,SHORT)
    fixed_report.save(data,table,SHORT)
    left_report.save(data,table,SHORT)
    inside_report.save(data,table,SHORT)
    depth_figure.plot(data)
    parts_report.save(data,table,SHORT)
    tap_report.save(data,table,SHORT)
    attribution_report.save(data,table)
    unseen_report.save(data,table)
    formula_report.save(data,table)
    initial_report.save(data,table,SHORT)
    rect_report.save_tables(data,table,SHORT)
    repeat_report.save_table(data,table,SHORT)
    cache_report.save(data,table,SHORT)
    product_report.save(data,table,SHORT)
    exchange_report.save(data,table,SHORT)
    core_tables(data)

def core_tables(data):
    background_table(data)
    main,ctrl,timing,cross,revisit,raw,dev,impl=[],[],[],[],[],[],[],[]
    for k,r in data.items():
        l=SHORT[k]
        d=r['development']
        i=r['selection']['edge']
        j=r['selection']['split']
        m=r['mlp']
        hs=','.join(map(str,r['heads']))
        c=r['candidate']
        f=r['free']
        def v(keys,op='correct'):return [f['arms'][a][op] for a in keys.split()]
        main.append([TITLES[k],r['L'],j,i,hs,m,f['n'],*v('before after best pair rest v vM')])
        dev.append([l,d['eligible'],d['all']['R'+str(j)],d['all'].get('R'+str(j+1),0),
                    d['all']['v'+str(i)],d['heads'][f'm{i}_{m}']])
        ctrl.append([l,c['eligible'],c['arms']['v'+str(i)],c['arms']['other_left'+str(i)],c['preserve_first']['same_right'+str(i)],
                c['arms']['except'+str(i)],c['arms']['all']])
        timing.append([l,f['n'],*v('vE vL suffix_pre suffix_post rescue')])
        w=r['cross']
        cross.append([l,w['n'],*[w['arms'][h][name] for h in ['pair','mlp'] for name in ['multiplier','digit']]])
        p=r['paired']
        a=p['arms']
        revisit.append([l,p['n'],a['before']['M'],a['after']['M'],a['after']['P'],a['delay']['M'],a['restore']['M'],a['rescue']['M']])
        raw.append([l,f['base_correct'],*v('before after pair v vM','unfiltered'),3200-f['same_decisions']])
        impl.append([l,*v('second temporary'),f['first_match'],f['contrasts']['rescue-suffix_post']['gain'],f['contrasts']['rescue-suffix_post']['loss']])
    for name,rows in [('main',main),('dev',dev),('ctrl',ctrl),('timing',timing),('cross',cross),('paired',revisit),('raw',raw),('more',impl)]:
        table('series_'+name,rows)

def figure(data):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'text.color':'#122b42',
          'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
          'xtick.color':'#354d5f','ytick.color':'#354d5f'})
    fig,axs=plt.subplots(2,3,figsize=(7.1,2.75),sharey=True,gridspec_kw={'wspace':.18,'hspace':.72})
    for idx,(ax,(k,r)) in enumerate(zip(axs.flat,data.items())):
        n=r['development']['eligible']
        x=np.arange(r['L'])
        for kind,label,col,mode in [('R','Replace R','#193951','-'),('temp','R for one block','#ac4a27','--'),('v','Value only','#008275','-')]:
            y=np.array([r['development']['all'][kind+str(i)] for i in x])/n
            if kind=='v':ax.bar(x,y,color=col,alpha=.86,width=1.05,label=label,zorder=3)
            else:ax.plot(x,y,mode,color=col,label=label,lw=1.25,zorder=4 if kind=='R' else 2)
        site=r['selection']['edge']
        ax.set_xticks([0,site,len(x)-1])
        ax.set_yticks([0,.5,1],['0','50','100'])
        ax.tick_params(length=0,pad=2)
        ax.set_ylim(-.05,1.06)
        ax.set_xlim(-.75,len(x)-.25)
        ax.grid(axis='y',color='#dbe3ea',linewidth=.7)
        ax.set_title(TITLES[k]+'  ('+str(n)+')',loc='left',fontsize=8.1,fontweight='bold',pad=5)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.54,-.12))
    fig.supylabel('Exact substitution (%)',x=.048,fontsize=8)
    fig.savefig(ROOT.parent/'figures/series.pdf',metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
if __name__=='__main__':
    subset=sys.argv[1:]
    measures={}
    for k in subset or MODELS:
        r=measures[k]=measure(k,partial=bool(subset))
        print(k,r['selection'],r['heads'],r['mlp'],r.get('free',{}).get('n'),r.get('cross',{}).get('n'),r.get('paired',{}).get('n'))
    if not subset:
        shared=common(measures)
        tables(measures)
        figure(measures)
        (ROOT/'results.json').write_text(json.dumps(dict(models=measures,common=shared),indent=2,allow_nan=False)+'\n')
