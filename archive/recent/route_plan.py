"""No model dependencies. Tests of joint versus separated read sites."""
import numpy as np
from plans import Edit

def plan(kinds,i,j=None,left=False):
    full=[h for h,t in enumerate(kinds) if t!='linear_attention']
    linear=[h for h,t in enumerate(kinds) if t=='linear_attention']
    def blocks(sites,kind='L'):
        return [Edit(h,kind,src=2) for h in sites]
    def at(k):return blocks([k])
    def right(sites):return [Edit(h,'right',src=3) for h in sites]
    source=[] if left else right([i])
    key=[Edit(i,'key',src=2)]
    out={'identity':[Edit(0,'L',src=0)],'site':at(i)+source}
    if j is None:
        for h in range(len(kinds)):
            out[f'single{h}']=at(h)+source
            if h==i:continue
            out[f'plus{h}']=at(i)+at(h)+source
            for role in ['T','U']:out[f'{role}{h}']=at(i)+blocks([h],role)+source
    else:
        out['second']=at(j)+source
        out['plus']=at(i)+at(j)+source
        for role in ['T','U']:
            out[role]=at(i)+blocks([j],role)+source
        out['key']=key+source
        out['key_value']=key+at(i)+source
        out['star']=at(i)+blocks([i],'star')+source
        out['key_plus']=key+at(i)+at(j)+source
        out['full_attention']=blocks(full)+source
        out['all_left']=blocks(range(len(kinds)))+source
        if linear:
            out['linear']=blocks(linear)+source
            out['add_linear']=blocks(linear)+at(i)+source
        if not left:
            out['all_both']=blocks(range(len(kinds)))+right(range(len(kinds)))
            out['same_both']=at(i)+at(j)+right([i,j])
    return out

def score(o):
    n,b,m,d=np.array(o['cases']).T
    meta=o['meta']
    def label(values):
        return np.array([[meta['digits'][int(i)] for i in str(x)]+meta['nl'] for x in values])
    targets={k:label(a) for k,a in zip(['B','X','Y','J'],[n*b,m*b,n*d,m*d])}
    y={k:np.array(v) for k,v in o['ids'].items()}
    ok=np.logical_and.reduce([(v==y[k]).all(1) for k,v in targets.items()])
    assert np.array_equal(y['reference'][:,0],y['B'][:,0])
    assert np.array_equal(y['reference'],y['identity'])
    choice=targets['X' if o['phase']=='left' else 'J']
    hits={k:(v==choice).all(1) for k,v in y.items()}
    return ok,hits

def select(o):
    assert o['phase']=='dev'
    ok,hits=score(o)
    return max([j for j in range(len(o['meta']['layers'])) if j!=o['site']],key=lambda j:int((hits[f'plus{j}']&ok).sum()))
