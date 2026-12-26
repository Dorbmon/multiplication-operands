"""Gated-delta comparisons at the input from the previous answer digit."""
from history_plan import BITS

PARTS=("T query","T key","T value","H key","H value","H decay","H write")
SITES=[(37,0),(37,1),(38,0),(38,1)]
LABELS=[*map(str,range(128)),*["only"+str(i) for i in range(32)],*["omit"+str(i) for i in range(32)]]
PREVIOUS=[[(s<<BITS.index('H'+str(i)))|(other<<BITS.index('H'+str(75-i))) for s in (0,1)] for i,other in SITES]
