"""Two ways of specifying the state for a mixed-multiplier request."""
import numpy as np

from chain import PROMPTS

LABELS = ('unchanged','opposite','high0','low0','high1','low1')
TENS = (2,5,8)
GRID = [(n,b) for n in range(10,100) for b in range(1,10)]


def targets(n,b,d):
    x = 10*(n//10)
    return [n*b,n*d,x*d+(n-x)*b,x*b+(n-x)*d,(x-10)*d+(n-x+10)*b,(x-10)*b+(n-x+10)*d]


def panel(tag):
    assert tag in ('dev', *PROMPTS)
    rows = []
    for n,b in GRID:
        if (n//10 in TENS) != (tag == 'dev'):
            continue
        for d in range(b+1, 10):
            if (n,b) in ((23,4),(67,5)) or (n,d) in ((23,4),(67,5)):
                continue
            t = targets(n,b,d)
            if min(t) < 100 or max(t) > 999 or t[0]%10 == t[1]%10:
                continue
            if len({x//10%10 for x in t}) == 6:
                rows.extend([[n,b,d],[n,d,b]])
    assert len(rows) == (382 if tag == 'dev' else 672)
    return rows


def index(n,b):
    return (n-10)*9 + b-1


def coefficients(rows):
    """Construct all displacement coefficients on the 810 ordinary inputs."""
    matrix = np.zeros((len(LABELS),len(rows),len(GRID)), dtype='f8')
    for i,(n,b,d) in enumerate(rows):
        tens = [r for r in TENS if r != n//10]
        def add(k,left,right,scale=1.):
            assert GRID[index(left,right)] == (left,right)
            matrix[k,i,index(left,right)] += scale
        add(0,n,b)
        add(1,n,d)
        for q in range(2):
            j = 2 + 2*q
            x = 10*(n//10-q)
            add(j,n,b)
            add(j,x,d)
            add(j,x,b,-1)
            add(j+1,n,d)
            for r in tens:
                for c,sign in ((d,-1),(b,1)):
                    add(j+1,10*r+n%10,c,sign/len(tens))
                    add(j+1,10*(r-q),c,-sign/len(tens))
    assert np.allclose(matrix.sum(-1),1.)
    # Check the identity on synthetic states with a general nonlinear
    # code for each term plus a left-number nuisance and a shared digit.
    n,b = np.array(GRID).T
    n0,b0,d0 = np.array(rows).T
    for q in range(2):
        # All requested units are nonzero. Exact multiples of ten are
        # pure high anchors under both accounts, so never move a ten
        # from them to their otherwise empty low component.
        assert (n0%10!=0).all()
        x,x0 = 10*(n//10-q*(n%10!=0)),10*(n0//10-q)
        f = lambda x,y,c: np.sin(.7*x*c)+np.cos(.03*y*c)+np.tanh(x+y)+c**2
        g = f(x,n-x,b)
        wanted = f(x0,n0-x0,d0) - np.cos(.03*(n0-x0)*d0) + np.cos(.03*(n0-x0)*b0)
        for j in (2+q*2,3+q*2):
            assert np.allclose(matrix[j] @ g, wanted, atol=1.e-10, rtol=0.)
    # Sparse lists keep the arithmetic and memory independent of the grid.
    length = int(np.count_nonzero(matrix,axis=-1).max())
    ix = np.zeros((*matrix.shape[:2],length), dtype=int)
    scale = np.zeros(ix.shape,dtype='f8')
    for j,i in np.ndindex(matrix.shape[:2]):
        src = np.flatnonzero(matrix[j,i])
        ix[j,i,:len(src)] = src
        scale[j,i,:len(src)] = matrix[j,i,src]
    for j in range(len(LABELS)):
        for i in range(len(rows)):
            v = np.bincount(ix[j,i],weights=scale[j,i],minlength=len(GRID))
            assert np.allclose(v,matrix[j,i])
    return ix,scale
