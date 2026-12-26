"""Draw the controlled computation and exact arm counts as a vector figure."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle
ROOT=Path(__file__).resolve().parent
theme=dict(ink='#122b42',teal='#006e65',rust='#a33720',sea='#ddefe8',cool='#e7eff4',gray='#526773',pale='#f9e8de')
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':7.65,'text.color':theme['ink']})

def main():
    data=json.loads((ROOT/'results.json').read_text())['original']
    fig,ax=plt.subplots(figsize=(7.06,2.12))
    ax.set_xlim(0,706)
    ax.set_ylim(0,212)
    ax.axis('off')
    def words(x,y,s,kind='ink',bold=False,align='center',size=None):
        ax.text(x,y,s,ha=align,va='center',color=theme[kind],weight='bold' if bold else 'normal',fontsize=size or 7.7,linespacing=1.25)
    def arrow(a,b,kind='gray',bend=0.):
        ax.add_patch(FancyArrowPatch(a,b,mutation_scale=8,linewidth=1,shrinkA=0,shrinkB=0,
             color=theme[kind],connectionstyle=f'arc3,rad={bend}',arrowstyle='-|>'))
    def box(x,y,w,v,c='cool',h=32):
        ax.add_patch(Rectangle((x,y-h/2),w,h,fc=theme[c],ec='none'))
        words(x+w/2,y,v,{'cool':'ink','sea':'teal','pale':'rust'}[c],True)
    words(0,201,'a   Allowed changes at each answer query',bold=True,align='left',size=8.7)
    words(442,201,'b   Exact products',bold=True,align='left',size=8.7)
    words(704,201,f"of {data['n']:,}",'gray',align='right')
    for x,h in [(126,'Block 16'),(219,'16–21'),(316,'Block 22'),(397,'22–23')]:
        words(x,171,h,'gray',True)
    for i,y in enumerate([141,54]):
        words(0,y,('At =','At later\nqueries')[i],bold=True,align='left')
        box(81,y,90,'H7, H8\nread new R','sea')
        box(186,y,66,'MLPs')
        box(270,y,93,'H0, H4, H6' if i else 'Held fixed','pale' if i else 'cool')
        box(378,y,40,'MLPs')
        for l,r in [(172,184),(253,268),(364,376)]:arrow((l,y),(r,y))
    arrow((225,123),(290,72),'rust',-.29)
    words(351,103,'Key and value at =','rust',True)
    words(0,14,'Other attention outputs come from an unedited run on the same prefix.','gray',align='left',size=6.50)
    ax.plot([430,430],[6,208],color='#c4ced5',lw=.65)
    for i,(arm,desc) in enumerate([
       ('unrestricted','Unrestricted'),('free_reads','Three heads'),('bounded','Only ='),('V','Value only'),('K','Key only'),('stack','No late read'),('triad','H7, H8, M20')]):
        value=data['arms'][arm]['correct']
        shade='rust' if arm=='bounded' else 'ink' if i<2 else 'gray'
        y=174-i*25.5
        words(442,y,desc,shade,arm=='bounded','left')
        x=547
        ax.add_patch(Rectangle((x,y-4.5),108,9,fc='#e4ebf0',ec='none'))
        ax.add_patch(Rectangle((x,y-4.5),108*value/data['n'],9,fc=theme[shade],ec='none'))
        words(705,y,f'{value:,}',shade,True,'right')
    fig.savefig(ROOT.parent/'figures/relay.pdf',bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':main()
