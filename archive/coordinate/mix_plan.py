"""Specify subspaces of the ten digit logits and select MLP coordinates."""
import numpy as np
import base64
from plan import grid,DEV

FRESH='13*6=78\n25*7=175\n82*4=328\n'
BLOCKS=(22,23)
SIZES=(1,4,16,64,256)
SEEDS=(1337,3381,8959,6511,5767)
BASIS=('digit','rest','linear','shape','both','quadratic','order2','pc1','pc2','pc4')
WIDTH=4864
TRAIN=[f for f in grid()if f[0]//10 in DEV]

def conditions():
    return (['hold','gate','up']+list(BASIS)
            +[name+str(n)for n in SIZES for name in ('keep','omit')]
            +['other64']+['random'+str(n)for n in SEEDS])

def encode(x):
    q=np.ascontiguousarray(x,dtype='<f4')
    assert np.isfinite(q).all()
    return base64.b64encode(q.tobytes()).decode()

def decode(x,*shape):
    q=np.frombuffer(base64.b64decode(x,validate=True),dtype='<f4').reshape(*shape).astype(float)
    assert np.isfinite(q).all()
    return q

def axes(data,block):
    # gamma is the final RMSNorm weight. B maps residual differences
    # to pre-normalization digit scores (before the scalar inverse RMS).
    B=decode(data['read'],10,896)
    i=np.arange(10)-4.5
    ramp=np.outer(i,i)/(i@i)
    center=np.eye(10)-.1
    u=i**2-(i**2).mean()
    q=np.outer(u,u)/(u@u)
    shape=center-ramp
    assert np.allclose(shape@shape,shape)
    k=str(block)
    # Uncentered SVD after subtracting each row's mean over the digits.
    delta=decode(data['responses'][k],len(TRAIN),10)
    _,_,vt=np.linalg.svd(delta@center,full_matrices=False)
    project=dict(digit=np.eye(10),rest=np.eye(10),linear=ramp,shape=shape,both=center,
                 quadratic=q,order2=q+ramp)
    for n in (1,2,4):
        project['pc'+str(n)]=vt[:n].T@vt[:n]
    assert tuple(project)==BASIS
    for p in project.values():
        assert np.allclose(p.T,p) and np.allclose(p@p,p)
    F=decode(data['weights'][k],10,WIDTH)
    rms=decode(data['rms'][k],WIDTH)
    def rank(P):
        score=np.linalg.norm(P@F,axis=0)*rms
        assert np.isfinite(score).all()
        return np.argsort(-score,kind='stable')
    a,b=(ramp,shape) if block==22 else (shape,ramp)
    return B,project,rank(a),rank(b)

def choices(data,block):
    B,P,primary,other=axes(data,block)
    indices={}
    for n in SIZES:
        indices['keep'+str(n)]=primary[:n]
        indices['omit'+str(n)]=primary[n:]
    indices['other64']=other[:64]
    for s in SEEDS:indices['random'+str(s)]=np.random.default_rng(s).choice(WIDTH,64,replace=False)
    assert set(conditions())==set(BASIS)|set(indices)|{'hold','gate','up'}
    return indices

def summary(data):
    out={}
    for block in BLOCKS:
        B,P,a,b=axes(data,block)
        k=str(block)
        response=decode(data['responses'][k],len(TRAIN),10)
        base=np.linalg.norm(response@P['both'])**2
        out[k]=dict(top=a[:max(SIZES)].tolist(),other=b[:64].tolist(),
                    fit={name:float(np.linalg.norm(response@p)**2/base)
                       for name,p in P.items()if name not in ('rest','digit')})
    return out
