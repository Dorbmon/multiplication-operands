"""Fixed query and head manipulations on the four-output test."""
from columns_plan import ORDER, label

READS = ("T", "H7", "H8", "omit")
LAYERS = list(range(16,24))
REGIONS = {"early":LAYERS[:5],"late":LAYERS[5:],"every":LAYERS}
SOURCES = ["E"]+["M"+str(i) for i in LAYERS]+list(REGIONS)+["post20","A22","channel","copy"]
MODES = SOURCES+[source+"-"+read for source in ("M20","copy") for read in READS]
CONTRASTS = [("M20","E"),("M20-T","M20"),("M20-T","M20-omit"),
             ("M20-H7","M20-H8"),("copy-T","copy-omit"),("copy-H7","copy-H8"),
             ("every","M20"),("post20","M20")]
BASE = ["n","target","m","r","edited","sham_b","sham_d"]
NAMES = BASE+[label(t,u,v) for t in MODES for u,v in ORDER]


def specification():
    result = {}
    for tag in MODES:
        start,_,read = tag.partition("-")
        for donor,setting in ORDER:
            result[label(tag,donor,setting)] = (start,donor,(read or "all") if setting=="d" else "off")
    return result
