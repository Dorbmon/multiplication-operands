"""Inspect the instantiated attention backend of each dense Qwen on the host."""
import sys
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from runtime import MODELS, path_for


def verify(key):
    name, rev = MODELS[key]
    path = path_for(key)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    before = config.get_text_config()
    model, log = AutoModelForCausalLM.from_pretrained(
        path, config=before, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True)
    assert not log.get("missing_keys") and not log.get("mismatched_keys")
    assert all(p.device.type == "cpu" for p in model.parameters())
    softmax = [(j, m.self_attn) for j, m in enumerate(model.model.layers) if hasattr(m, 'self_attn')]
    assert [i for i, _ in softmax] == [i for i, kind in enumerate(before.layer_types) if kind == "full_attention"]
    assert all(m.config._attn_implementation == "sdpa" for _, m in softmax)
    print(name, rev, "loading configuration", before._attn_implementation,
          "instantiated", model.config._attn_implementation, "softmax blocks", [i for i, _ in softmax], flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:] or ("q25", "q35s", "q35m", "q35b"):
        verify(key)
