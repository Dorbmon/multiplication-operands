"""Separate the immediate write of a recurrent head from propagation to later tokens."""
from panel import DEV

ARMS=['base','target','sham','full','now','future','computed','coefficient','fixed_V','table',
      'negative','wrong','blocks01','after01','block0','block1','no0','no1',
      'table01','table_late','stop','through']
def calibration():return [10*a+u for a in sorted(DEV) for u in range(10)]
def variants(i):
    return [name for name,p in [
           ('blocks01',i<2),('after01',i>=2),('block0',i==0),('block1',i==1),('no0',i!=0),('no1',i!=1)]if p]
