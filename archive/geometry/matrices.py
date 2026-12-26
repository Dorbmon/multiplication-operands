"""Extract the output-weight Gram matrices with no prompt or model execution."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from design import ALL,HERE,location

def collect(key):
    directory=location(key)
    config=json.loads((directory/'config.json').read_text())
    c=config.get('text_config',config)
    heads=c['num_attention_heads']
    depth=c['num_hidden_layers']
    kinds=c.get('layer_types',['full_attention']*depth)
    expected={i for i in range(depth) if kinds[i] in ['full_attention','sliding_attention']}
    outputs={}
    for file in sorted(directory.glob('*.safetensors')):
        with file.open('rb') as f:
            h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
            start=f.tell()
            for name,info in h.items():
                m=re.fullmatch(r'model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.o_proj\.weight',name)
                if not m:continue
                i=int(m.group(1))
                assert i in expected and i not in outputs
                groups=c['num_key_value_heads']
                if kinds[i]=='full_attention' and c.get('num_global_key_value_heads'):
                    groups=c['num_global_key_value_heads']
                assert heads%groups==0
                g=heads//groups
                a,b=info['data_offsets']
                f.seek(start+a)
                raw=f.read(b-a)
                if info['dtype']=='BF16':
                    w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4')
                else:
                    assert info['dtype']=='F32'
                    w=np.frombuffer(raw,'<f4')
                rows,width=info['shape']
                assert width%heads==0 and rows==c['hidden_size']
                # Same ordering of shared value groups as repeat_kv. Each
                # row of y lists the output columns for one query head.
                y=w.reshape(rows,width).T.reshape(groups,g,-1).astype(np.float64)
                gram=y @ y.transpose(0,2,1)
                outputs[i]=dict(kind=kinds[i],tensor=name,sha256=hashlib.sha256(raw).hexdigest(),
                     width=width//heads,groups=groups,gram=gram.tolist())
                del y,w,raw
    assert set(outputs)==expected
    return dict(checkpoint=ALL[key],depth=depth,heads=heads,blocks=dict(sorted(outputs.items())))

if __name__=='__main__':
    result={}
    for k in ALL:
        result[k]=collect(k)
        print(k,len(result[k]['blocks']),flush=True)
    path=HERE/'data'/'grams.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
