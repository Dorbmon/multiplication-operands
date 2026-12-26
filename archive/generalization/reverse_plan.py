"""Disentangle the paths from the leftmost digit of b*n through the operator."""
from panel_shift import sample,cases

SOFT=1
STATE=2
QK=4
LAG1=8
REST=16
ALL=31
SITES=(15,19)

def rows(phase):
    if phase=='screen':return cases()
    if phase=='test':return [list(v)for v in sample('test')]
    raise KeyError(phase)

def design():
    choices={}
    def add(key,mask=0,blockset=range(24),clamp=None,swap=None):
        choices[key]={'mask':[mask if i in blockset else 0 for i in range(24)],'clamp':clamp or {},'swap':swap or {}}
    for m in range(32):add('m'+str(m),m)
    for i in [5,6,14,15]:add('after'+str(i),ALL,range(i,24))
    for i in [5,14]:
        add('alone'+str(i),ALL,[i])
        add('omit'+str(i),ALL,set(range(24))-{i})
    add('five_and_fourteen',ALL,[5,14])
    for name,group in [('O','O'),('N','TU'),('OTU','OTU')]:
        add('hold'+name,ALL,clamp={j:0 for j in group})
        add('give'+name,clamp={j:1 for j in group})
    for i,sites in [('first',SITES[:1]),('last',SITES[1:]),('both',SITES)]:
        for source in ('S','O','SO','TU','SOTU'):
            add(i+source,swap={str(h):source for h in sites})
    return choices
