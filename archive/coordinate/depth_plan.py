"""Clamps in causal order starting at the attention output of block 22."""
MODULES=('M22','A23','M23')
def settings(native):
    x={f'mask{m}':dict(mask=m,formula='exact')for m in range(8)}
    for mode in ['original','value','constant','averaged','key','constant_key','flip']:
        x[mode]=dict(mask=7,formula=mode)
    if native:
        x['constant_direct']=dict(mask=0,formula='constant')
        x['value_direct']=dict(mask=0,formula='value')
    return x
