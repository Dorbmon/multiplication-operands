"""Arithmetic operator comparisons for the two multiplier heads."""
from input_plan import panel
MIXED='23*4=92\n57+5=62\n81-8=73\n'
TASKS=('mul','add','sub')
def prefix(tag,name):
    assert tag in ('native','mixed')
    return panel(name)['prefix'] if tag=='native' else MIXED
def edits():
    # destination, coefficient source, match projected norm
    a={}
    for dest in (7,8):
        for src in (7,8):
            a[f'w{dest}a{src}']=(dest,src,False)
            if src!=dest:a[f'w{dest}n{src}']=(dest,src,True)
        a[f'unit{dest}']=(dest,None,False)
        a[f'fixed{dest}']=(dest,None,True)
    return a

def width_cases(width):
    from itertools import permutations
    from input_plan import calculate
    ops='*+-' if width==2 else '*+'
    rows=[]
    for n in range(10,100):
        if n//10 in (2,5,8):continue
        for b,d in permutations(range(1,10),2):
            if all(len(str(calculate(op,n,x)))==width for op in ops for x in (b,d)):
                rows.append([n,b,d])
    assert len(rows)=={2:186,3:224}[width]
    return rows
