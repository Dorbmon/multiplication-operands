"""All single-block interruptions feeding the first U value, on the test grid."""
from pathlib import Path

def plot(data):
    import numpy as np
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    keys=('q25','q35s','q35m','q35b')
    labels=('Qwen2.5-0.5B','Qwen3.5-0.8B','Qwen3.5-4B','Qwen3.5-9B-Base')
    series={}
    for k in keys:
        if 'inside' not in data.get(k,{}):continue
        r=data[k]['inside']
        d=r['test']['terms']
        t=np.arange(data[k]['selection']['full'])
        series[k]=(t,[d[f'one{i}']['error']for i in t],[d[f'omit{i}']['error']for i in t],
                    [d.get(f'before{i+1}',d['all'])['error']for i in t])
    if not series:return
    top=max(1.0,max(max(x) for row in series.values() for x in row[1:]))
    palette=['#1f4162','#b04d25','#00806e']
    style={'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,
           'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
           'axes.titlecolor':'#142e44','text.color':'#142e44','xtick.color':'#3c5365','ytick.color':'#3c5365'}
    with mpl.rc_context(style):
        fig,axes=plt.subplots(2,2,figsize=(6.95,3.35),sharey=True)
        fig.subplots_adjust(top=.90,bottom=.21,left=.104,right=.996,hspace=.62,wspace=.12)
        handles=None
        for k,label,ax in zip(keys,labels,axes.flat):
            if k not in series:
                ax.axis('off')
                continue
            x,*arr=series[k]
            ax.set_title(label,fontweight='bold',loc='left',pad=5,fontsize=8.3)
            ax.set_ylim(-.05,top*1.04)
            ax.set_xlim(-.45,len(x)-.55)
            ticks=list(range(0,len(x),3))
            if ticks[-1]<len(x)-1:
                if ticks[-1]==len(x)-2:ticks[-1]=len(x)-1
                else:ticks.append(len(x)-1)
            ax.set_xticks(ticks)
            ax.set_yticks(np.arange(0,top+.01,.5))
            ax.grid(axis='y',color='#dbe3ea',lw=.7,zorder=0)
            ax.tick_params(length=0,pad=2)
            for q,col,marker,lab,style in zip(arr,palette,['o','s','^'],['Only this block','Omit this block','Through this block'],['-','--','-']):
                ax.plot(x,q,marker=marker,ms=3,markeredgewidth=0,lw=1.2,color=col,label=lab,linestyle=style)
            handles=ax.get_legend_handles_labels()
        fig.supxlabel('Block',x=.55,y=.097,fontsize=8)
        fig.supylabel('Relative squared error',y=.55,x=.016,fontsize=8)
        fig.legend(*handles,loc='lower center',bbox_to_anchor=(.55,-.014),ncol=3,frameon=False,handlelength=1.8)
        fig.savefig(Path(__file__).resolve().parents[1]/'figures/inside.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
