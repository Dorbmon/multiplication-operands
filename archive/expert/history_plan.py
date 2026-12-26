"""All choices of preceding positions for the Qwen4 units query."""
import base64
import hashlib
import numpy as np

from reset_plan import DATA,ROOT,PROMPTS,ORDER,NAMES,label,rows
from plan import table

BITS=tuple(p+str(i) for i in range(33,40) for p in ('E','H') if i>33 or p=='E')
COUNT=1<<len(BITS)
END=COUNT-1
E_ONLY=sum(1<<j for j,k in enumerate(BITS) if k.startswith('E'))
H_ONLY=END-E_ONLY
ORDERED=[NAMES.index(label('ME_'+w,u,v)) for w in ('keep','reset') for u,v in ORDER]


def inputs(tag):
    data=table('reset_q4_'+tag)
    assert data['rows']==rows() and data['tag']==tag and data['meta']['prefix']==PROMPTS[tag]
    assert data['names']==NAMES and data['bs']==2 and len(data['parts'])==74
    ids,z=[np.concatenate([h[k] for h in data['parts']],axis=1) for k in ('ids','scores')]
    assert ids.shape==(len(NAMES),147,4) and z.shape==(*ids.shape,11)
    layout=lambda x:x[ORDERED].reshape(2,4,147,*x.shape[2:]).swapaxes(1,2)
    y,scores=layout(ids),layout(z)
    assert np.array_equal(y[0,:,:,:2],y[1,:,:,:2])
    assert np.array_equal(scores[0,:,:,:2],scores[1,:,:,:2])
    digest=hashlib.sha256(ids.astype('<i4').tobytes()+z.astype('<f4').tobytes()).hexdigest()
    return data['meta'],digest,ids,y,scores


def encode(x,dtype):
    return base64.b64encode(x.astype(dtype,copy=False).tobytes()).decode('ascii')


def decode(x,dtype,shape):
    raw=base64.b64decode(x,validate=True)
    return np.frombuffer(raw,dtype=dtype).reshape(shape)
