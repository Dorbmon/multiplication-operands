"""Optional comparison of the independent forward with a local Transformers model."""
import argparse
import json
from pathlib import Path

import numpy as np

from from_weights import Full, Change, PREFIX, encode, default_weights, show
from upper_cpu import REV, DIGEST


def check(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    from torch.nn.attention import sdpa_kernel, SDPBackend

    model = Full(path)
    root = path.parent
    t = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ref = AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
                dtype=torch.float32, attn_implementation="sdpa").eval()
    assert not next(ref.parameters()).is_cuda
    facts = [(34, 6), (68, 3), (34, 3), (38, 8), (38, 6), (38, 3), (49, 9), (99, 9)]
    items = [(n, b) for n in range(1, 100) for b in range(1, 10)]
    texts = [PREFIX + f"{n}*{b}=" for n, b in items]
    ids = t(texts, add_special_tokens=False)["input_ids"]
    assert ids == [encode(text) for text in texts]
    token = torch.tensor([ids[items.index(row)] for row in facts])
    batch = model.prompt(facts)
    logits = []
    output, gaps = batch.run(inspect=logits)
    assert np.array_equal(batch.run(Change(values=batch.state["v"]))[0], output)
    assert np.array_equal(batch.run(Change(copy16=batch.state))[0], output)
    assert np.array_equal(batch.run(Change(write0=batch.state["M0"]))[0], output)
    max_errors = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for i, actual in enumerate(logits):
            out = ref(token, use_cache=False, logits_to_keep=1).logits[:, -1]
            assert out.shape == actual.shape
            err = float(np.max(np.abs(out.numpy() - actual)))
            max_errors.append(err)
            assert err < 0.003, err
            assert np.array_equal(out.argmax(-1).numpy(), output[:, i])
            token = torch.cat((token, out.argmax(-1, keepdim=True)), -1)
    return dict(revision=REV, sha256=DIGEST, torch=torch.__version__,
                transformers=transformers.__version__, numpy=np.__version__,
                prompt_count=len(texts), logits=sum(x.size for x in logits),
                facts=facts, tokens=output.tolist(), rendered=list(map(show, output)),
                max_logit_errors=max_errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=default_weights())
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = json.dumps(check(args.weights), indent=2)
    if args.write:
        (Path(__file__).resolve().parent / "data" / "from_weights_check.json").write_text(result + "\n")
    print(result)
