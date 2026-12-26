"""Re-evaluate the prefix with and without the donor intervention after the tens."""
from columns_plan import CASES, ORDER, label, SITES, AT, DATA, ROOT, PROMPTS, rows

SOURCES = ["XE","ME","XH","MH"]
MODES = ["XE_full","ME_full"]+[a+"_"+b for a in SOURCES for b in ("keep","reset")]+["copy"]
LATE = ["T","omit","27","31"]
EXTRA = [a+"_"+b for a in ("ME_reset","copy") for b in LATE]
NAMES = (list(CASES)+[label(t,u,v) for t in MODES for u,v in ORDER]
       + [label(t,u,"d") for t in EXTRA for u in ("m","r")])
assert len(NAMES)==len(set(NAMES))
READS = {"edited":"all","sham_d":"all"}
for t in MODES+EXTRA:
    for donor in ("m","r"):
        READS[label(t,donor,"d")] = t.split("_")[-1] if t in EXTRA else "all"


def role(t,u,v):
    # Settings with no right edit are identical for all timing variants.
    if v=="b" and t in EXTRA:
        t = t.rsplit("_",1)[0]
    return label(t,u,v)


def pairs():
    for a in SOURCES:
        yield a+"_reset",a+"_keep"
    for a in ("ME_reset","copy"):
        yield a+"_T",a
        yield a+"_T",a+"_omit"
        yield a+"_27",a+"_31"
