"""Controls for changing the same factor on either side of the asterisk."""
from panel_shift import sample

def plans(reverse):
    hs=list(range(14))
    pair=[7,8]
    active=[11]if reverse else pair
    other=[i for i in hs if i not in active]
    # First item changes M0. Other items operate on the value at block 16.
    # Base/target use this equation's order. Same/cross use the other order.
    d={'base':['none','none',[],[]],'sham':['none','base',hs,hs]}
    for key,g in [('every',hs),('seven',[7]),('eight',[8]),('pair',pair),('eleven',[11]),('other',other)]:
        d[key]=['none','target',g,g]
    for mode,early,late in [('early',active,[]),('answer',[],active),
                            ('every_early',hs,[]),('every_answer',[],hs),
                            ('other_early',other,[]),('other_answer',[],other)]:
        d[mode]=['none','target',early,late]
    for label,heads in [('cross',active),('opposite',hs),('same',active),('same_all',hs)]:
        d[label]=['none','cross'if label in ('cross','opposite')else 'same',[],heads]
    for label,heads in [('first',[]),('stop',active),('stop_other',other),('stop_all',hs)]:
        d[label]=['target','base'if heads else 'none',heads,heads]
    for label,early,late in [('before',active,[]),('direct',[],active),('before_all',hs,[]),('direct_all',[],hs)]:
        d['stop_'+label]=['target','base',early,late]
    d['first_cross']=['cross','none',[],[]]
    d['first_same']=['same','none',[],[]]
    return d
