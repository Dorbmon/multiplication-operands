"""Interchange at one routed expert while preserving native expert weights."""
from groups_plan import SITE,RECEIVER,ALL
from scoring import load,Scores
from groups_plan import choose,singles
EXPERT=135

def setups():
    choice=choose(Scores(load('q4_groups_dev')),singles())
    assert choice['selected']==[9,10,12,13]and choice['later']==31
    return {'primary':{SITE:list(ALL)},'both':{SITE:choice['selected'],31:list(ALL)}}

def arms():
    # Edited skip, source of route/other inputs, input to exchange,
    # time window for the exchange, if any.
    return {
        'read':(1,1,None,'all'),
        'sham':(0,0,None,'all'),
        'hold_all':(1,0,None,'all'),
        'hold_135':(1,1,135,'all'),
        'hold_e':(1,1,135,'E'),
        'hold_later':(1,1,135,'later'),
        'hold_63':(1,1,63,'all'),
        'hold_86':(1,1,86,'all'),
        'only_135':(1,0,135,'all'),
        'only_e':(1,0,135,'E'),
        'only_later':(1,0,135,'later'),
        'insert_all':(0,1,None,'all'),
        'insert_135':(0,0,135,'all'),
    }
