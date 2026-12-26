# Checkpoint attribution

The standalone programs use selected weights, contractions and numerical projections of checkpoint weights. They are derived research materials prepared by the authors. They use selected projections of the attention, gated MLP, normalization and output weights in place of the original full parameter matrices. The standalone packages include per-operand measurements and these projections. They do not contain the language models or a list of correct products.

| File tag | Source checkpoint and revision | Source notice | Included license |
| --- | --- | --- | --- |
| q25 | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Copyright 2024 Alibaba Cloud | [Apache 2.0](Qwen2.5-0.5B.txt) |
| q35s | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | Copyright 2026 Alibaba Cloud | [Apache 2.0](Qwen3.5-0.8B.txt) |

The license texts are copied from these exact revisions. The digit programs use the checkpoint tags above. The two decoder files named decoder_original.npz and decoder_new.npz both use Qwen2.5-0.5B. They include subsets of the original weights, measured backgrounds and fitted corrections to the selected output weights. The derivatives.npz file uses the same Qwen2.5-0.5B checkpoint. It contains the step-specific derivative matrices, selected nonlinear weights and means used by the second decoder. The transformations and controls are documented in the paper and the extraction programs. The original model authors did not prepare or evaluate these reductions.
