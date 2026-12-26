"""Check every downloaded Qwen4 weight file against the fixed Hub manifest."""
import hashlib
import json
from pathlib import Path
import os
from checkpoints import MODELS

def verify():
    m=json.loads(Path(__file__).with_name('q4_manifest.json').read_text())
    assert MODELS['q4']==(m['name'],m['revision'])
    folder=Path(os.environ.get('MODEL_Q4',Path.home()/'.cache/huggingface/hub'/('models--'+m['name'].replace('/','--'))/'snapshots'/m['revision']))
    for name,v in m['shards'].items():
        path=folder/name
        assert path.stat().st_size==v['bytes'],name
        with path.open('rb') as fp:digest=hashlib.file_digest(fp,'sha256').hexdigest()
        assert digest==v['sha256'],name
        print('Verified',name,flush=True)
if __name__=='__main__':verify()
