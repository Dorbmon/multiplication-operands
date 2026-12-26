"""A specified serial path and the corresponding bypasses."""
SOURCES=('four','mean','reverse','full','no7','no8','no20','only20','actual_change')
ARMS=('X','Y','Z','XY','XZ','YZ','XYZ','to_X','to_Y','direct','serial','serial_Z','step',
      'up','gate','other_up','other_gate','simple','linearized','negative','norm','nil')
NATIVE=('base','same','mean','conditional','flip','zero','up','down')
PATCH=('same','right','only','with','mirror','static','reset','h7','h8')

def fit_stats(groups):
    import numpy as np
    v=np.concatenate([r['z']for r in groups])
    h=np.vstack([r['ids']['base']for r in groups])[:,0]-15
    assert len(v)==215 and np.isfinite(v).all()
    return dict(mean=float(v.mean()),std=float(v.std()),
             means=[float(v[h==j].mean()) if j and j in h else float(v.mean())for j in range(10)])
