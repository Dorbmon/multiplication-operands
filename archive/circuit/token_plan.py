"""All sites, token subsets and tests for the multi-query interaction study."""
from source_plan import SITES

QUERIES=("E","H","T","W")
EXTRA=("EH","ET","HT","EHT")
COMBINED=("omit","stop","just")
COMMON=("omit","stop","both","cross")
def design():
    jobs={"full":("","all","live")}
    for q in (*QUERIES,*EXTRA):
        for k in (SITES+("all",) if q in QUERIES else ("all",)):
            for op in ((*COMMON,"just") if q in QUERIES else COMBINED):
                if k=="H8" and op!="omit":continue
                if op=="cross" and k!="all" and not k.startswith("M"):continue
                if op=="just" and k!="all":continue
                jobs[q+"_"+op+"_"+k]=(q,k,op)
    return jobs


def counterparts():
    pairs={"full":"full","E_omit_all":"none","E_stop_all":"stop_all",
           "E_cross_all":"without_cross","E_cross_M20":"except20","E_just_all":"just_cross"}
    for site in SITES:
        for k in ("omit","stop","both"):
            if site=="H8" and k!="omit":continue
            pairs[f"E_{k}_{site}"]=k+"_"+site
    return pairs
