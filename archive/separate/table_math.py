"""Construct changes using actual and separately measured operand differences."""
import torch
import torch.nn.functional as F
from layout import EXCHANGE,FORWARD,VERIFY,TEMPLATES,LHS,RHS,REFS

def norm_match(a,ref):
    return a*(ref.norm(dim=1,keepdim=True)/a.norm(dim=1,keepdim=True).clamp(min=1e-12))

def angle(a,b):
    return torch.stack([a.norm(dim=1),b.norm(dim=1),F.cosine_similarity(a,b)],dim=1)

class Terms:
    def __init__(self,g,u,y,project):
        self.write=project
        self.y=y.float()
        self.g=g.float()
        self.u=u.float()
        self.n=len(self.g)
        assert g.shape==u.shape and self.n==len(y)==900
        self.G=self.build(self.g)
        self.U=self.build(self.u)
    def build(self,f):
        d=len(f[0])
        h=f.view(90,10,d)
        x=h[:,1]
        mean=x.mean(0)
        tens=x.view(9,10,d).mean(1)
        units=x.view(9,10,d).mean(0)
        right=h[[q-10 for q in REFS]].mean(0)
        def trend(t,v):
            a=torch.tensor(t,dtype=torch.float32,device=f.device)
            a=a-a.mean()
            return (a[:,None]*v).sum(0)/a.square().sum()
        return dict(one=x,zero=h[:,0],two=h[:,2],avg=h[:,:3].mean(1),
                  tens=tens[:,None,:].expand(9,10,d).reshape(90,d),
                  units=units.repeat(9,1),digits=(tens[:,None,:]+units[None,:,:]-mean).reshape(90,d),
                  linear=trend(LHS,x),multiplier=trend(RHS,right[RHS]),
                  right=right,ten=h[0])
    def changes(self,k):
        i,j,l,e=k.T
        assert (i//10==l//10).all() and (j//10==e//10).all()
        assert (i%10==j%10).all()and(l%10==e%10).all()
        n,m=i//10,j//10
        b,d=i%10,l%10
        def left(q,x,f):
            if q=='native':return f[j]-f[i]
            if q=='linear':return x[q]*(m-n)[:,None]
            return x[q][m]-x[q][n]
        def right(q,x,f):
            if q=='native':return f[l]-f[i]
            if q=='multiplier':return x[q]*(d-b)[:,None]
            return x[q][d]-x[q][b]
        L={q:(left(q,self.G,self.g),left(q,self.U,self.u))for q in
           ('native','zero','one','two','avg','tens','units','digits','linear')}
        R={q:(right(q,self.G,self.g),right(q,self.U,self.u))for q in
           ('native','right','ten','multiplier')}
        return L,R
    @staticmethod
    def methods():
        q={m:(m,'right')for m in ('one','zero','two','avg','digits','tens','units')}
        q.update(ten=('one','ten'),left=('native','right'),right=('one','native'),
                  linear=('linear','multiplier'),number_l=('linear','right'),
                  number_r=('one','multiplier'),actual=('native','native'))
        assert set(q)==set(TEMPLATES)|{'actual'}
        return q
    def cross(self,k,labels=None):
        L,R=self.changes(k)
        out={}
        for method,(a,b)in self.methods().items():
            if labels is not None and method not in labels:continue
            x,y=L[a]
            z,w=R[b]
            out[method]=self.write(x*w+z*y)
            if method=='one':
                out['left_gate']=self.write(x*w)
                out['right_gate']=self.write(z*y)
        for a,b,c in [('one','left_gate','right_gate'),('digits','tens','units')]:
            if all(i in out for i in [a,b,c]):
                assert torch.allclose(out[a],out[b]+out[c],atol=2e-4,rtol=2e-4)
        return out
    def exchange(self,k):
        a,b,t=k.unbind(1)
        da=self.cross(a)
        db=self.cross(b)
        dt=self.cross(t,{'actual','one'})
        delta={q:db[q]-v for q,v in da.items()}
        exact=delta['actual']
        ctrl=dt['actual']-da['actual']
        sl=dt['one']-da['one']
        z=self.y[a[:,3]]
        out=dict(same=z,whole=self.y[b[:,3]],delete=z-da['actual'],actual=z+exact,
                 prior_control=z+ctrl,prior_size=z+norm_match(ctrl,exact))
        for key in (*TEMPLATES,'left_gate','right_gate'):
            out[key]=z+delta[key]
        out.update(size=z+norm_match(delta['one'],exact),control=z+sl,matched=z+norm_match(sl,delta['one']),
                    negative=z-delta['one'])
        assert tuple(out)==EXCHANGE
        return a[:,3],out,{q:angle(v,exact)for q,v in delta.items()}
    def forward(self,k):
        b,l,r,j=k.T
        L,R=self.changes(k)
        start=self.y[b]
        total=self.y[l]+self.y[r]-start
        g,u=self.g[b],self.u[b]
        def terms(x,y):
            v,w=L[x]
            t,z=R[y]
            l=self.write(g*w+u*v)
            r=self.write(g*z+u*t)
            c=self.write(v*z+t*w)
            add=start+(l+self.write(v*w))+(r+self.write(t*z))
            return start+l+self.write(v*w),start+r+self.write(t*z),add+c,add,c
        core=terms('one','right')
        true=terms('native','native')
        out=dict(same=start,whole=self.y[j],sum=total,mixed=total+true[4],
                left=core[0],right=core[1],one=core[2],additive=core[3])
        for key in ('zero','two','avg','ten','digits','linear'):
            out[key]=terms(*self.methods()[key])[2]
        out.update(actual_l=terms('native','right')[2],actual_r=terms('one','native')[2],
                   wrong=core[3]-core[4])
        assert tuple(out)==FORWARD
        ref=self.y[j]-start
        return b,out,{q:angle(v-start,ref)for q,v in out.items()}
    def verify(self,k):
        z=self.y[k[:,3]]
        terms=self.cross(k,{'actual','one','zero','two','avg','digits'})
        c=terms['actual']
        out=dict(same=z,delete=z-c,restore=z+(c-c))
        for key in ('one','zero','two','avg','digits'):out[key]=z+(terms[key]-c)
        out['negative']=z-(c+terms['one'])
        assert tuple(out)==VERIFY
        return k[:,3],out,{q:angle(v,c)for q,v in terms.items()}
