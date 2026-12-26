"""Checkpoints for the output matrix study. The final two are prospective tests."""
import sys, os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'recent'),str(ROOT/'whole')]
from checkpoints import MODELS as SERIES
from scheme import MODELS as WHOLE

EXTRA={
    'qa':('Qwen/Qwen2.5-1.5B','8faed761d45a263340a0528343f099c05c9a4323'),
    'qb':('Qwen/Qwen3.5-2B','15852e8c16360a2fea060d615a32b45270f8a8fc')
}
ALL={**SERIES,**{k:v[:2] for k,v in WHOLE.items()},**EXTRA}

def location(key):
    name,revision=ALL[key]
    return Path(os.environ.get('MODEL_'+key.upper(),Path.home()/'.cache'/'huggingface'/'hub'/('models--'+name.replace('/','--'))/'snapshots'/revision))
