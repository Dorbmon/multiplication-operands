import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(8)
REVISIONS = {
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "HuggingFaceTB/SmolLM2-1.7B": "effd688a12921b4cc83e3312b6feb579f70f9c71",
    "allenai/OLMo-2-0425-1B": "a1847dff35000b4271fa70afc5db10fd29fedbdf",
}


def load(key):
    path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + key.replace("/", "--"))
        / "snapshots"
        / REVISIONS[key]
    )
    t = AutoTokenizer.from_pretrained(path)
    print(path, t.tokenize("37*9=333\n37×9=333"))
    m = (
        AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    return t, m.cuda()
