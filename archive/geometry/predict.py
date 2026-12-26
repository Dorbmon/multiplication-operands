"""Read only output-matrix inner products and model shapes to choose the block."""
import json
from hashlib import sha256
import numpy as np
from design import HERE,EXTRA,ALL
SOURCE=HERE/'data'/'grams.json'
LOCK=HERE/'PREDICTIONS.md'

def scores(model):
    rows={}
    for b,t in model['blocks'].items():
        a=np.asarray(t['gram'])
        n=t['groups']
        g=model['heads']//n
        assert a.shape==(n,g,g) and np.isfinite(a).all()
        assert np.allclose(a,a.transpose(0,2,1))
        if g==1:continue
        mag=np.sqrt(np.diagonal(a,axis1=1,axis2=2))
        r=a/mag[:,:,None]/mag[:,None,:]
        eig=np.linalg.eigvalsh(r)
        assert np.min(eig)>-1e-8 and np.allclose(eig.sum(axis=1),g)
        s=(eig[:,-1]-1)/(g-1)
        rows[int(b)]=dict(primary=float(s.mean()),single=float(s.max()),
            cosine=float(np.abs(r-np.eye(g)).max()),depth=-abs(3*int(b)-2*model['depth']),
            groups=s.tolist())
    return rows

def winners(rows):
    return {k:max(rows,key=lambda i:(rows[i][k],-i)) for k in ['primary','single','cosine','depth']} if rows else {}

def read():
    data=json.loads(SOURCE.read_text())
    assert list(data)==list(ALL)
    for k,v in data.items():assert tuple(v['checkpoint'])==ALL[k]
    return {k:scores(m) for k,m in data.items()}

def document():
    records=read()
    doc=['# Fixed forecasts from output weights','',
        'These are zero-based block indices. Each primary forecast applies both to',
        'the largest fall on delaying the residual swap and to the strongest',
        'right-value read. The other three forecasts are descriptive controls.',
        'The arithmetic tests on these two models follow this record.','',
        '| Model | Primary | Score | Top group | Largest absolute cosine | Two thirds |',
        '|---|---:|---:|---:|---:|---:|']
    for k,(name,_) in EXTRA.items():
        rows=records[k]
        a,b,c,d=winners(rows).values()
        doc.append(f"| {name} | {a} | {rows[a]['primary']:.8f} | {b} | {c} | {d} |")
    doc+=['','## Model revisions','']+['* '+name+' at '+rev for name,rev in EXTRA.values()]
    doc+=['','## SHA-256 before the two arithmetic runs','']
    for file in [HERE.parent/'recent'/'OUTPUTS.md',HERE/'design.py',HERE/'matrices.py',HERE/'predict.py',SOURCE]:
        doc.append('* '+str(file.relative_to(HERE.parent))+'  '+sha256(file.read_bytes()).hexdigest())
    return '\n'.join(doc)+'\n'

if __name__=='__main__':
    print(document(),end='')
