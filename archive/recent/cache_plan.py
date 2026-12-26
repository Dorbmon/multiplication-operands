"""Pure CPU definitions of the continuation study."""
import numpy as np
from plans import Edit

class Outcomes:
    def __init__(self,o):
        self.o=o
        self.kinds=o['meta']['layers']
        self.L=len(self.kinds)
        self.full=[i for i,k in enumerate(self.kinds) if k!='linear_attention']
        self.n,b,d=np.array(o['pairs']).T
        m=o['meta']
        def label(rows):return np.array([[m['digits'][int(t)] for t in str(x)]+m['nl'] for x in rows])
        self.base=label(self.n*b)
        self.goal=label(self.n*d)
        assert np.all((self.base[:,0]==self.goal[:,0])&(self.base[:,1]!=self.goal[:,1])&(self.base[:,2]!=self.goal[:,2]))
        self.ids={k:np.asarray(v) for k,v in o['ids'].items()}
        self.hit={k:(v==self.goal).all(1) for k,v in self.ids.items()}
        self.ok=(self.ids['clean']==self.base).all(1)&self.hit['target']
        self.margin={}
        for k,x in o.get('digit_logits',{}).items():
            y=np.array(x)
            sel=np.arange(len(b))
            self.margin[k]=y[sel,(self.n*d//10)%10]-y[sel,(self.n*b//10)%10]
    def count(self,k):return int((self.ok&self.hit[k]).sum())
    def rank(self,k):return (self.count(k),float(self.margin[k][self.ok].mean()))
    def select(self):
        out={}
        for role in ('R','E','v','ev'):
            out[role]=max(range(self.L),key=lambda i:self.rank(f'{role}{i}'))
            out[role+'_full']=max(self.full,key=lambda i:self.rank(f'{role}{i}'))
        return out
    def summary(self):
        return dict(n=int(self.ok.sum()),total=len(self.ok),count={k:self.count(k) for k in self.ids},
             raw={k:int(h.sum()) for k,h in self.hit.items()},
             preserve={k:int((self.ok&(v==self.base).all(1)).sum()) for k,v in self.ids.items()},
             second={k:int((self.ok&(v[:,1]==self.goal[:,1])).sum()) for k,v in self.ids.items()})

def scan(L,read):
    def every(what,indices):return [Edit(j,what) for j in indices]
    plans={'identity':[Edit(0,'R',src=0)],'sham':[Edit(read,'ev',src=0)]}
    for t in ['R','E','v','ev']:
        for j in range(L):plans[f'{t}{j}']=[Edit(j,t)]
    for t in ('R','E','RE'):
        plans[t+'_all']=every(t,range(L))
        plans[t+'_early']=every(t,range(read+1))
        plans[t+'_late']=every(t,range(read+1,L))
    return plans

def heads(dev):
    picks=dev.select()
    out={'identity':[Edit(0,'R',src=0)]}
    for t in ['v','ev']:
        i=picks[t+'_full']
        out[t]=[Edit(i,t)]
        out['sham_'+t]=[Edit(i,t,src=0)]
        for h in range(dev.o['heads'][i]):out[f'{t}_{h}']=[Edit(i,t,(h,))]
    return out

def choose(dev,h):
    selected=dev.select()
    return {t:sorted(range(dev.o['heads'][selected[t+'_full']]),key=lambda a:h.rank(f'{t}_{a}'),reverse=True) for t in ['v','ev']}

def test(dev,h,read):
    order=choose(dev,h)
    sel=dev.select()
    plans={k:v for k,v in scan(dev.L,read).items() if '_' in k or k in ('identity','sham')}
    for role in ['R','E','v','ev']:
        i=sel[role]
        plans[role]=[Edit(i,role)]
        if role in ('v','ev'):
            j=sel[role+'_full']
            hh=order[role]
            for k,group in [('all',None),('best',hh[:1]),('pair',hh[:2]),('rest',hh[2:])]:
                plans[role+'_'+k]=[Edit(j,role,group)]
    plans['R_main']=[Edit(read,'R')]
    plans['E_main']=[Edit(read,'E')]
    for role in ['R','E']:
        i=sel[role]
        plans[role+'_except']=[Edit(j,role) for j in range(dev.L) if j!=i]
    return plans

def generation(dev,h,site):
    """R and E denote whole pre-block states. v and ev are softmax values."""
    order=choose(dev,h)
    sel=dev.select()
    ri=sel['v_full']
    ei=sel['ev_full']
    layers=list(range(dev.L))
    early=layers[:site+1]
    late=layers[site+1:]
    spec={
        'identity':{},
        'R_all':{'R':layers},'E_all':{'E':layers},'RE_all':{'R':layers,'E':layers},
        'R_early':{'R':early},'E_late':{'E':late},'RE_late':{'R':late,'E':late},
        'split':{'R':early,'E':late},
        'R':{'R':[sel['R']]},'E':{'E':[sel['E']]},
        'both':{'R':[sel['R']],'E':[sel['E']]},
        'R_one':{'R':[sel['R']],'E':layers},
        'E_one':{'R':layers,'E':[sel['E']]},
        'R_minus':{'R':[i for i in layers if i!=sel['R']],'E':layers},
        'E_minus':{'R':layers,'E':[i for i in layers if i!=sel['E']]},
        'v_all':{'v':ri},'ev_all':{'ev':ei},
        'v_pair':{'v':ri,'n':2},'ev_pair':{'ev':ei,'n':2},
        'values':{'v':ri,'ev':ei},'pairs':{'v':ri,'ev':ei,'n':2},
        'triples':{'v':ri,'ev':ei,'n':3},
    }
    for plan in spec.values():
        if 'n' not in plan:continue
        ks=plan.pop('n')
        selected=plan['heads']={}
        for op in ('v','ev'):
            if op not in plan:continue
            key=str(plan[op])
            selected[key]=sorted(set(selected.get(key,[])+order[op][:ks]))
    return spec
