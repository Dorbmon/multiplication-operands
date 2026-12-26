"""Camera-ready vector figures and table rows from the verified archive."""
from pathlib import Path
import json
import gzip
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

HERE=Path(__file__).resolve().parent
OUTPUT=HERE.parent/'figures'
TABLES=HERE.parent/'tables'
METRICS=json.loads((HERE/'results.json').read_text())
INK='#122b42'
TEAL='#006e65'
RUST='#aa4128'
FAINT='#e5edf2'
SEA='#dfefeb'
PALE='#f9e7df'
GRAY='#536572'
mpl.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,
 'text.color':INK,'xtick.color':INK,'ytick.color':INK,'axes.labelcolor':INK,
 'axes.edgecolor':GRAY,'axes.spines.right':False,'axes.spines.top':False})

def save(fig,name):
    fig.savefig(OUTPUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.024,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def get(name):
    with gzip.open(HERE/'data'/(name+'.json.gz')) as f:return json.load(f)

def table(name,rows):
    text=''.join(' & '.join(str(v) for v in row)+r' \\'+'\n' for row in rows)
    (TABLES/(name+'.tex')).write_text(text)

def timeline():
    d=get('specificity')
    idx=d['pairs'].index([34,6,3])
    arms=['clean','post16','post16_later78','post15']
    def display(name):
        ids=d['arms'][name][idx]
        assert ids[3]==198 and all(15<=k<=24 for k in ids[:3])
        return ''.join(str(k-15) for k in ids[:3])
    assert [display(k) for k in arms]==['204','104','102','102']
    fig,ax=plt.subplots(figsize=(3.36,1.72))
    ax.set_xlim(0,10)
    ax.set_ylim(-.1,5.8)
    ax.axis('off')
    ax.text(.05,5.45,'34 × 6 = 204',weight='bold',fontsize=9.2)
    ax.annotate('',(6.15,5.57),(3.75,5.57),arrowprops={'arrowstyle':'->','color':GRAY,'lw':1})
    ax.text(9.94,5.45,'34 × 3 = 102',weight='bold',fontsize=9.2,color=TEAL,ha='right')
    ax.text(.05,4.4,'R and = at',weight='bold')
    ax.text(5.18,4.4,'Effective R',ha='center',weight='bold')
    ax.text(9.94,4.4,'Output',ha='right',weight='bold')
    ax.plot([.06,9.94],[4.12]*2,color=INK,lw=.7)
    for i,(label,reads) in enumerate([('Unchanged',[6,6,6]),('After B16',[3,6,6]),('After + fix',[3,3,3]),('Before B16',[3,3,3])]):
        y=3.55-i*1.0
        ax.text(.05,y,label,va='center')
        for j,v in enumerate(reads):
            x=4.04+j*1.13
            color=[TEAL,GRAY][v==6]
            ax.add_patch(Rectangle((x-.505,y-.38),1.015,.76,fc=SEA if v==3 else FAINT,ec='none'))
            ax.text(x,y,str(v),va='center',ha='center',color=color,weight='bold')
        ax.add_patch(FancyArrowPatch((6.95,y),(8.23,y),arrowstyle='-|>',mutation_scale=8,lw=.8,color=GRAY))
        for j,c in enumerate(display(arms[i])):
            color=TEAL if c=='102'[j] else RUST
            ax.text(8.64+.51*j,y,c,weight='bold',ha='center',va='center',color=color,fontsize=9.5)
    save(fig,'timeline')

def matrices():
    r=METRICS['graph']
    g=r['graph_test']['arms']
    count=g['graph']['correct']
    z=np.full((8,7),np.nan)
    for i,j in r['edges']:
        a=([7,8]+r['nodes']).index(i)
        b=(r['nodes']+[24]).index(j)
        z[a,b]=count-g[f'without_{i}_{j}']['correct']
    fig,axs=plt.subplots(1,2,figsize=(6.98,2.68),gridspec_kw={'wspace':.42,'width_ratios':[1,1.05]})
    ax=axs[0]
    cmap=LinearSegmentedColormap.from_list('teal',[PALE,FAINT,'#98cdc3',TEAL])
    ax.imshow(z,aspect='auto',cmap=cmap,norm=mpl.colors.SymLogNorm(30,vmin=-60,vmax=max(500,np.nanmax(z))))
    ax.set_xticks(range(7),[str(i) for i in r['nodes']]+['Out'])
    ax.set_yticks(range(8),['H7','H8']+[f'M{i}' for i in r['nodes']])
    for i,j in zip(*np.nonzero(np.isfinite(z))):
        v=int(z[i,j])
        ax.text(j,i,str(v).replace('-','−'),color='white' if v>=265 else INK,ha='center',va='center',fontsize=7.2)
    ax.set_xlabel('Receiving MLP or output')
    ax.set_title('(a)  Leading-digit losses by connection',loc='left',fontsize=8.4,weight='bold',pad=9)
    tile_grid(ax)
    ax=axs[1]
    # The ordinary equations include every error. Horizontal jitter
    # separates points with the same true tens digit and has no other role.
    data=HERE.parent/'coordinate'/'data'
    with gzip.open(data/'short.json.gz') as file:
        raw=json.load(file)
    assert raw['first']==3533
    part=raw['results']['original_native']
    p=np.asarray(part['rows']).prod(1)
    z=np.concatenate([g['z']for g in part['groups']])
    first=p//100
    tens=p//10%10
    goal=np.stack((first+15,tens+15,p%10+15,np.full_like(p,198)),1)
    y=np.vstack([g['ids']['base']for g in part['groups']])
    wrong=y[:,0]!=goal[:,0]
    clean=(y==goal).all(1)
    later=~clean&~wrong
    assert (len(p),int(clean.sum()),int(wrong.sum()))==(398,373,15)
    rng=np.random.default_rng(5129)
    x=tens+rng.uniform(-.24,.24,len(tens))
    ax.set_xlim(-.55,9.55)
    ax.set_ylim(-46,29)
    ax.set_xticks(range(10))
    ax.set_yticks(range(-40,21,10))
    ax.grid(axis='y',lw=.55,color=FAINT,zorder=0)
    ax.axhline(0,lw=.7,color='#aec2c8',zorder=1)
    ax.scatter(x[clean],z[clean],c='#528b90',alpha=.58,s=6.5,linewidths=0,zorder=2,label='Correct')
    med=[np.median(z[(tens==i)&clean]) for i in range(10)]
    ax.plot(range(10),med,lw=1.5,color=INK,zorder=3)
    ax.scatter(x[later],z[later],marker='x',s=16,c='#6a4394',linewidths=1.05,zorder=4,label='Later error')
    ax.scatter(x[wrong],z[wrong],marker='^',s=18,c=RUST,edgecolors='white',linewidths=.3,zorder=5,label='First digit high')
    ax.legend(loc='lower left',fontsize=7,frameon=False,handlelength=1.12,labelspacing=.24,
              handletextpad=.42,borderpad=.12,markerscale=1.06)
    ax.tick_params(length=2.6,pad=3)
    ax.set_xlabel('True tens digit')
    ax.set_ylabel('Channel 3533 activation')
    ax.set_title('(b)  One channel at the tens decision',loc='left',fontsize=8.4,weight='bold',pad=9)
    save(fig,'circuits')

def tile_grid(ax):
    for i in np.arange(.5,len(ax.get_xticks())):ax.axvline(i,color='white',lw=.8)
    for i in np.arange(.5,len(ax.get_yticks())):ax.axhline(i,color='white',lw=.8)
    ax.tick_params(length=0,pad=4)

def units():
    pred=np.full((10,9),-1)
    f=get('unit_table')['folds']
    for j in '01234':
        for (x,d),token in zip(f[j]['pairs'],f[j]['prediction']['main']):
            pred[x,d-1]=token-15
    assert np.all((pred>=0)&(pred<10))
    wrong=pred!=np.arange(10)[:,None]*np.arange(1,10)[None,:]%10
    assert wrong.sum()==3
    fig,ax=plt.subplots(figsize=(3.1,2.67))
    ax.imshow(wrong,aspect='auto',cmap=mpl.colors.ListedColormap([SEA,RUST]))
    for (i,j),p in np.ndenumerate(pred):
        ax.text(j,i,str(p),color='white' if wrong[i,j] else INK,weight='bold' if wrong[i,j] else 'normal',
                fontsize=7.2,ha='center',va='center')
    ax.set_xticks(range(9),range(1,10))
    ax.set_yticks(range(10))
    ax.set_xlabel('Multiplier')
    ax.set_ylabel('Units of left operand')
    ax.set_title('Units predicted from two digits',loc='left',fontsize=8.4,weight='bold',pad=9)
    tile_grid(ax)
    save(fig,'units')

def boundary():
    bars=METRICS['boundary']['arms']
    labels={'15':'Before attention','15R':r'\quad $R$ only','15E':r'\quad $E$ only',
        'restore_7_all':r'\quad Restore H7','restore_8_all':r'\quad Restore H8',
        'restore_78_all':r'\quad Restore H7 and H8','restore_other_all':r'\quad Restore other 12',
        'delayA':'Delay past attention','delayA_v7':r'\quad Supply H7','delayA_v8':r'\quad Supply H8',
        'delayA_v78':r'\quad Supply H7 and H8','delayA_vall':r'\quad Supply all 14',
        'A':'Recompute after attention','refitA_v78':r'\quad Supply H7 and H8','16':'Recompute after MLP'}
    def row(k):
        label=labels[k]
        if k in ['delayA','A']:label=r'\midrule '+label
        return [label]+[bars[k][u] for u in ['M','P','B']]
    table('boundary',[row(k) for k in labels])
    c=METRICS['crossed']['arms']
    keys=['7','8','78']+[f'm{i}' for i in range(16,24)]+['ztop']
    names=['H7','H8','H7 + H8']+[f'M{i}' for i in range(16,24)]+['M20, 32 channels']
    table('crossed',[[label]+[c[k][v] for v in ('multiplier','digit','original','new')] for k,label in zip(keys,names)])
    a=METRICS['grid']['natural']['arms']
    labels={'7':'H7','8':'H8','78':'H7 and H8','other':'Other 12','all':'All 14','78_E':'Pair, equals only',
            '78_later':'Pair, later only','key':'Pair, keys only','mean':'Pair, mean code','unrelated':'Pair, other left',
            'same_b':'Pair, same right'}
    def row2(k):
        label=labels[k]
        if k in ['78_E','mean']:label=r'\midrule '+label
        return [label]+[a[k][v] for v in ['correct','preserve','all_correct']]
    table('value',list(map(row2,labels)))
    q=METRICS['pathways']
    u=METRICS['units']['arms']
    m=q['paths_test']['arms']
    table('per_mlp',[[str(i),m[f'block_{i}' if i!=20 else 'block']['correct'],
                    m[f'only_{i}' if i!=20 else 'only']['correct']]+[u[k+str(i)]['joint'] for k in ('fix','add','insert')] for i in range(16,24)])

if __name__=='__main__':
    timeline()
    matrices()
    units()
    boundary()
