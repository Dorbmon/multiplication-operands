"""Entry into the rest of the answer through later reads of the equals sign."""
from collections import OrderedDict
SOURCES=["G","V","W"]
SITES=["Block 21","Three","Other 22","Block 23"]
HEADS=(0,4,6)
STATES={"F":"Original","G":"Changed","V":"First8 Part","W":"First8 Rest"}

def plans():
    # Bits for 21, 22 selected, 22 remainder, 23. Special settings
    # restrict the change to selected heads only. Keep all queries live.
    d=OrderedDict()
    for mask in range(16):d[str(mask)]=(False,mask,HEADS,"both","all")
    for k in ("key","value"):d[k]=(False,2,HEADS,k,"all")
    for k in ("first","later"):d[k]=(False,2,HEADS,"both",k)
    for h in HEADS:d["H"+str(h)]=(False,2,(h,),"both","all")
    d["except_later"]=(False,15,HEADS,"both","first")
    for mask in (0,2,13,15):d["shared"+str(mask)]=(True,mask,HEADS,"both","all")
    return d
