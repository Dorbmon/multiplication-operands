"""Reuse only completed batches from a matching interrupted invocation.

Optional per-stage storage in a separate directory, never read by the scorers.
"""
from pathlib import Path
import gzip,hashlib,json,os
class Resume:
    def __init__(self,name,header,modules):
        self.path=None
        if not os.environ.get('TRIAL_CACHE'):return
        contents=json.dumps(header,sort_keys=True,ensure_ascii=False).encode()
        folder=Path(__file__).resolve().parent
        for item in sorted(set(modules+['runtime','checkpoints','mapped','fixed_groups','interchange','panel'])):
            contents+=(folder/(item+'.py')).read_bytes()
        sha=hashlib.sha256(contents).hexdigest()
        self.path=Path(os.environ['TRIAL_CACHE'])/name/sha
        self.path.mkdir(parents=True,exist_ok=True)
    def __call__(self,key,fn):
        if self.path is None:return fn()
        p=self.path/(str(key)+'.json.gz')
        if p.is_file():
            print('resuming',key,flush=True)
            return json.loads(gzip.decompress(p.read_bytes()))
        y=fn()
        z=p.with_suffix('.partial')
        z.write_bytes(gzip.compress(json.dumps(y,allow_nan=False).encode(),mtime=0))
        z.replace(p)
        return y
