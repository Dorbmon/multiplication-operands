"""Pure intervention definitions used for inference and offline verification."""
from dataclasses import dataclass
from scoring import chosen_sites
@dataclass(frozen=True)
class Edit:
    where:int
    kind:str
    heads:tuple|None=None
    when:str='all'
    src:int=1

def scan(L):
    out={'identity':[Edit(0,'R',src=0)],'sham':[Edit(L//2,'v',src=0)]}
    for i in range(L):
        for mode in ['R','temp','v']:out[mode+str(i)]=[Edit(i,mode)]
    out['all']=[Edit(i,'v') for i in range(L)]
    return out

def heads(dev):
    out={'identity':[Edit(0,'R',src=0)]}
    for i in chosen_sites(dev):
        out[f'full{i}']=[Edit(i,'v')]
        out[f'sham{i}']=[Edit(i,'v',src=0)]
        for h in range(dev.o['heads'][i]):
            out[f'h{i}_{h}']=[Edit(i,'v',(h,))]
        for j in range(i,dev.levels):
            out[f'm{i}_{j}']=[Edit(i,'v'),Edit(j,'block')]
    return out

def test(dev,selected):
    L=dev.levels
    out={'identity':[Edit(0,'R',src=0)],'sham':[Edit(dev.select()['edge'],'v',src=0)]}
    for k in ['all','linear','attention']:
        mask=[i for i,z in enumerate(dev.kinds) if k=='all' or (k=='linear')==(z=='linear_attention')]
        if mask:out[k]=[Edit(i,'v') for i in mask]
    for i,info in selected.items():
        h,j=info['order'][:2]
        receiver=info['receiver']
        rest=tuple(k for k in info['order'] if k not in [h,j])
        for label,group in [('best',(h,)),('second',(j,)),('pair',(h,j)),('rest',rest),('v',None)]:
            out[f'{label}{i}']=[Edit(i,'v',group)]
        out[f'vE{i}']=[Edit(i,'v',when='E')]
        out[f'vL{i}']=[Edit(i,'v',when='later')]
        out[f'vM{i}']=[Edit(i,'v'),Edit(receiver,'block')]
        out[f'pairM{i}']=[Edit(i,'v',(h,j)),Edit(receiver,'block')]
        out[f'other_left{i}']=[Edit(i,'v',src=3)]
        out[f'same_right{i}']=[Edit(i,'v',src=4)]
        out[f'pair_other{i}']=[Edit(i,'v',(h,j),src=3)]
        out[f'except{i}']=[Edit(l,'v') for l in range(L) if l!=i]
    i=dev.select()['split']
    out['before']=[Edit(i,'R')]
    if i+1<L:out['after']=[Edit(i+1,'R')]
    else:out['after']=[Edit(0,'R',src=0)]
    out['temporary']=[Edit(i,'temp')]
    out['suffix_pre']=[Edit(i,'RE')]
    out['suffix_post']=[Edit(i,'postRE')]
    out['rescue']=[Edit(i,'v',when='later'),Edit(i,'postRE')]
    out['pair_rescue']=[Edit(i,'v',tuple(selected[i]['order'][:2]),'later'),Edit(i,'postRE')]
    return out

