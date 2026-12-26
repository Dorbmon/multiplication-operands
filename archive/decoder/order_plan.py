"""Both directions between three-digit products with the same leading digit."""
from itertools import combinations
from settings import test

MASKS=("0","2","5","7")

def pairs():
    def key(row):
        n,b=test_rows[row]
        return (n*b,b)
    test_rows=test()
    result=[]
    for i,j in combinations(range(len(test_rows)),2):
        (n,b),(m,d)=test_rows[i],test_rows[j]
        if n==m or b==d or not (n*b//100==m*d//100>0):continue
        result.append(sorted([i,j],key=key))
    assert len(result)==11592
    return result
