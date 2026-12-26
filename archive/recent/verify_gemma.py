"""Verify the text-only Gemma run against native multimodal model logits."""
import gc
import torch
from transformers import Gemma4UnifiedForConditionalGeneration
from runtime import Model,Format,archive

@torch.inference_mode()
def run():
    f=Format('g4')
    facts=[(34,6),(34,3),(37,9),(37,4),(68,3),(97,8),(58,9),(45,3),(76,5),(22,9)]
    x=f.batch(facts,[n*b for n,b in facts])
    s=Model('g4')
    def summary(m):
        return {k:(str(v.dtype),v.detach().flatten()[:20].float().cpu().tolist()) for k,v in m.named_buffers()}
    buf=summary(s.m.model)
    ours=s.m(x,use_cache=False,logits_to_keep=4).logits
    print('ours',ours.argmax(-1).tolist(),flush=True)
    del s
    gc.collect()
    torch.cuda.empty_cache()
    native,info=Gemma4UnifiedForConditionalGeneration.from_pretrained(f.path,local_files_only=True,
                dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys'), str(info)[:400]
    native.requires_grad_(False).eval()
    class Ref:pass
    ref=Ref()
    ref.m=Ref()
    ref.m.model=native.model.language_model
    ref.m.lm_head=native.lm_head
    ref.layers=ref.m.model.layers
    Model.stream(ref,3)
    refbuf=summary(ref.m.model)
    print('changes',[(n,t[0],refbuf[n][0]) for n,t in buf.items() if refbuf[n]!=t][:10])
    print('types',ref.m.model.layers[0].layer_scalar.dtype)
    masks={}
    def get_mask(m,args,kw):
        masks.update(kw['attention_mask'])
    hook=ref.m.model.register_forward_pre_hook(get_mask,with_kwargs=True)
    target=native(input_ids=x,use_cache=False,logits_to_keep=4).logits
    hook.remove()
    print('masks', {k:None if v is None else tuple(v.shape) for k,v in masks.items()})
    direct=ref.m.model(x,use_cache=False).last_hidden_state[:,-4:]
    cap=ref.m.model.config.final_logit_softcapping
    same=torch.tanh(ref.m.lm_head(direct)/cap)*cap
    masked=ref.m.model(x,attention_mask=masks,use_cache=False).last_hidden_state[:,-4:]
    masked=torch.tanh(ref.m.lm_head(masked)/cap)*cap
    print('with native masks',float((target-masked).abs().max()))
    print('same input to native text tower, max difference',float((same-ours).abs().max()))
    print('native delta',float((target-ours).abs().max()),'equal logits',torch.equal(target,ours))
    print('answer',target.argmax(-1).tolist())
    assert torch.equal(target.argmax(-1),ours.argmax(-1))
    archive('g4_validation',dict(facts=facts,reference=target.argmax(-1).tolist(),text=ours.argmax(-1).tolist(),
                               masked_error=float((target-masked).abs().max()),mask_shapes={k:None if v is None else list(v.shape)for k,v in masks.items()},
                               max_error=float((target-ours).abs().max()),tower_max_error=float((same-ours).abs().max())))
if __name__=='__main__':run()
