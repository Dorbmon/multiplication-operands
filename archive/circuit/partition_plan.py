"""Independent cache sources for the two operands, with fixed depth masks."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'decoder'))
from settings import test
from chain import BACKGROUND,PROMPTS

BLOCKS=tuple(range(24))
GROUPS=(tuple(range(16)),(16,),tuple(range(17,24)))
MODES=('token','first')
NAMES=('left early','left 16','left late','right early','right 16','right late')


def plans(mode):
    assert mode in MODES
    def where(mask):
        return tuple(i for j,segment in enumerate(GROUPS) if mask&(1<<j) for i in segment)
    jobs={}
    for z in range(64):jobs[str(z)]=(where(z&7),(),where(z>>3),False)
    for i in BLOCKS:
        drop=tuple(j for j in BLOCKS if j!=i)
        take=tuple(sorted({16,i}))
        jobs[f'drop{i}']=(drop,(),drop,False)
        jobs[f'give{i}']=(take,(),take,False)
    jobs['sign']=((),BLOCKS,BLOCKS,False)
    jobs['plus']=(BLOCKS,BLOCKS,BLOCKS,False)
    if mode=='token':
        jobs['together']=(BLOCKS,(),BLOCKS,True)
        jobs['actual']=(BLOCKS,BLOCKS,BLOCKS,True)
    return jobs
