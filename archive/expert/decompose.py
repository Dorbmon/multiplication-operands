"""Decompose a change of gated activations into three terms before the down projection."""
import numpy as np
from plan import matched,unpack

def act(g,u):
    return (g/(1+np.exp(-g)))*u

def compute(obs,indices):
    z=unpack(obs['z'])
    g,u=[unpack(obs[k]).astype('f')for k in ('g0','u0')]
    i,j,k,l=indices.T
    a=g/(1+np.exp(-g))
    y=a*u
    O=y[j]+y[k]-y[i]
    C=(a[j]-a[i])*(u[k]-u[i])+(a[k]-a[i])*(u[j]-u[i])
    gate=act(g[j]+g[k]-g[i],u[j]+u[k]-u[i])
    D=gate-(O+C)
    A=y[l]-gate
    err=y[l]-O-C-D-A
    assert np.abs(err).max()<1e-4
    return dict(old=z[l],whole=y[l],O=O,C=C,D=D,A=A,error=err)

def outcomes(obs,rect):
    z=unpack(obs['z'])
    a=compute(obs,rect)
    i,j,k,l=rect.T
    y=a['old']
    c,d,w=[a[key]for key in ('C','D','A')]
    delta=c+d+w
    base=y-delta
    assert np.allclose(base,a['O']+(y-a['whole']),atol=2e-4)
    rnd=np.random.default_rng(14804).standard_normal(y.shape)
    sign=np.random.default_rng(18241).choice([-1.,1.],y.shape)
    return dict(same=y,old=z[i],left=z[j],right=z[k],add=base,local=base+c+d,mixed=base+c,
         gate=base+d,upstream=base+w,remove_c=y-c,remove_d=y-d,remove_a=y-w,actual=a['whole'],
         direct=a['O'],direct_local=a['O']+c+d,noise=base+matched(rnd,c),sign=base+c*sign,
         reverse=base-c,scale=base+matched(base-z[i],c),negative=y-2*delta)

def exchange(obs,cross):
    p,q,r=[compute(obs,i)for i in cross.transpose(1,0,2)]
    y=p['old']
    a,b,t=[w['C']for w in (p,q,r)]
    c=b-a
    d=q['D']-p['D']
    u=q['A']-p['A']
    noise=np.random.default_rng(6320).standard_normal(c.shape)
    ctrl=t-a
    assert np.min(np.linalg.norm(ctrl,axis=1))>0
    return dict(same=y,whole=q['old'],mixed=y+c,gate=y+d,upstream=y+u,local=y+c+d,
            total=y+c+d+u,control=y+ctrl,matched=y+matched(ctrl,c),negative=y-c,
            delete=y-a,additive=y+matched(q['O']-p['O'],c),random=y+matched(noise,c),
            local_control=y+ctrl+r['D']-p['D'],up_control=y+r['A']-p['A'],
            no_a=y-u,add_only=y+b)
