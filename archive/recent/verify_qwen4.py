"""Independent text inference check against the official multimodal loader.

The native path concatenates the N-gram table in host memory. For the
large-model validation, allow about 120 GiB of available host memory in
addition to any RAM-backed files. The analysis itself requires no weights.
"""
import gc
import resource
import os
from types import SimpleNamespace
import torch
from transformers import Qwen4MoeForConditionalGeneration
from runtime import Model,Format,archive
from mapped import SplitLookup

@torch.inference_mode()
def main():
    f=Format('q4')
    facts=[(34,6),(34,3),(37,9),(37,4),(68,3),(97,8),(58,9),(45,3),(76,5),(22,9)]
    x=f.batch(facts,[n*b for n,b in facts])
    s=Model('q4')
    print('mapped method',s.m.config._experts_implementation,flush=True)
    assert s.m.config._experts_implementation=='grouped_mm'
    lookups=[m for m in s.m.modules() if isinstance(m,SplitLookup)]
    assert len(lookups)==1
    lookup=lookups[0]
    test_ids=torch.tensor(sorted(set([0]+[i-1 for i in lookup.edges[1:]]+lookup.edges[1:-1])))
    rows=lookup(test_ids)
    ours=s.m(x,use_cache=False,logits_to_keep=4).logits
    print('mapped tokens',ours.argmax(-1).tolist(),flush=True)
    expected_buffers={k:b.cpu().clone() for k,b in s.m.model.named_buffers()}
    del s,lookup,lookups
    gc.collect()
    torch.cuda.empty_cache()
    print('loading standard model',flush=True)
    native,info=Qwen4MoeForConditionalGeneration.from_pretrained(
        f.path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',
        experts_implementation='grouped_mm',output_loading_info=True)
    print('official info',{k:(len(v),list(v)[:3]) for k,v in info.items() if v},flush=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys')
    native.requires_grad_(False).eval()
    text=native.model.language_model
    reference=SimpleNamespace(m=SimpleNamespace(model=text,lm_head=native.lm_head),layers=text.layers)
    embedding=next(p for k,p in text.named_parameters() if k.endswith('ngram_embedding.weight'))
    assert torch.equal(embedding.index_select(0,test_ids),rows)
    mismatch=[k for k,b in text.named_buffers() if not torch.equal(expected_buffers[k],b.cpu())]
    print('buffer mismatch',mismatch,flush=True)
    Model.stream(reference,0)
    truth=native(input_ids=x,use_cache=False,logits_to_keep=4).logits
    print('official tokens',truth.argmax(-1).tolist(),flush=True)
    print('error',float((truth-ours).abs().max()),'host max rss KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert truth.isfinite().all() and torch.equal(truth.argmax(-1),ours.argmax(-1))
    archive('q4_vendor_validation' if os.getenv('Q4_VENDOR') else 'q4_validation',dict(facts=facts,reference=truth.argmax(-1).tolist(),text=ours.argmax(-1).tolist(),
          max_error=float((truth-ours).abs().max()),equal_logits=bool(torch.equal(ours,truth)),
          table_boundary_rows=len(test_ids),mismatched_buffers=mismatch,experts=text.config._experts_implementation))
if __name__=='__main__':main()
