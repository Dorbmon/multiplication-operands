"""Two opposed readings by the same attention head, in complete generations."""
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"recent"))
from panel import ALT_PREFIX,rectangles,extra_rectangles
from checkpoints import PREFIX

LAYOUTS={"original":PREFIX, "extra":ALT_PREFIX}
ROLES=("none","T","U","R","TU","TR","UR","TUR","add","double","V","K")
SCOPES=("four","all")
MODES={"base":("plain","none"),"left":("plain","none"),"right":("plain","none"),
       "target":("plain","none"),"sham":("plain","none"),
       "left4":("left","none"),"left8":("left","TU"),
       "right4":("right","none"),"right8":("right","R"),
       "v78":("v78","none"),"eight":("eight","TUR")}
for scope in SCOPES:
    for role in ROLES:
        MODES[scope+"_"+role]=(scope,role)
# The treated branch chooses the generated tokens in both runs.
REFERENCES={}
for scope in SCOPES:
    for other in ("none","add"):
        for how,start,source in (("restore","TUR",other),("give",other,"TUR")):
            name=scope+"_"+how+"_"+other
            MODES[name]=(scope,start)
            REFERENCES[name]=(scope,source)
NAMES=list(MODES)
PAIRS={"original":rectangles, "extra":extra_rectangles}
RMS=("left","right","joint","mixed")
METRICS=["mass_left","mass_right","mass_total","error","value_error","kernel",
        "kernel_size",*RMS,*["out_"+k for k in RMS]]


def change(scope,role):
    # For each group of fourteen heads, list the positions to change.
    keys=[""]*14
    if scope in ("four","eight","left"):
        keys[10]="U"
        keys[11]="TU"
    if scope in ("four","eight","right"):
        keys[7]="R"
    if scope=="eight":keys[0]="U"
    if scope=="all":keys=["TUR"]*14
    keys[8]="" if role in ("none","V") else ("TUR" if role in ("add","double","K") else role)
    values=keys.copy()
    if role=="K":values[8]=""
    if role=="V":values[8]="TUR"
    if scope=="v78":values[7]=values[8]="R"
    return keys,values
