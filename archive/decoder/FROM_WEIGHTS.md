# Replaying the causal experiments from tokens

The experiments in circuit/precision.py already compare two precisions in
one model implementation. This further check asks whether the same
interventions can be implemented independently of the model library,
its attention kernel, hooks, batching logic and tokenizer. We know the
original results. This is a software and precision check on existing
questions and cases. It provides no new independent test examples.

## Plan

* Read the pinned Qwen2.5-0.5B weights locally. Use NumPy float32, a direct
  encoding for the symbols in the prompt, full rotary embeddings and
  full-vocabulary greedy generation. No exported activations or previously
  generated IDs may be supplied to the model. Use all 24 blocks with a
  causal cache updated one token at a time. The two demonstrations are
  part of the input. Reuse states of identical prompt prefixes.
* Reconstruct the 2,510 directed changes from the arithmetic grid. Test
  H7, H8, both and the remaining heads at the receiving queries. Copy
  actual alternative prompt residuals just after block 16 with and without
  changed subsequent H7 and H8 reads. Test the first MLP write with and
  without restoration of the two reads. Give M20 only the direct change
  in the output of attention, give it the full changed input, remove the
  direct contribution, or restore the original. Feed both branches the
  same generated tokens, chosen by the branch that supplies the output.
* Use the same 160 paired comparisons, with two isolated prompts per
  case and the local reference. Start with the difference after block
  15, delay that identical difference across attention, and test
  interruption and rescue at the value reads. Test a late difference
  computed anew as a separate condition.
* Compare the first four generated IDs, including the newline for three
  digits. Keep all disagreements with the previous float32 GPU study.
  Count exact changes without filtering the input domain first. Report
  both the common clean subset and the complete denominators. Record
  disagreements with the earlier bfloat16 runs separately. For the first
  MLP interventions use the archived float32 and bfloat16 runs in links/.
* Before the full replay, check the small example against the published
  tokenizer and a direct unedited Transformers forward in float32. Also
  test identity when the supplied multiplier is unchanged. No edit to
  a shared value cache may be used for the per-head interventions.

## Run one intervention

Use Python 3.10 or newer, NumPy and the [pinned weight file](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors).
The code reads this file locally and verifies its SHA-256. No model
library or GPU is required. Run in the directory with from_weights.py.
Omit the first line if the snapshot is already in the standard
Hugging Face cache. Allow about 4 GB of host memory.

~~~sh
export Q25_WEIGHTS=/path/to/model.safetensors
export OPENBLAS_NUM_THREADS=2
python from_weights.py 34 6 68 3
python from_weights.py 34 6 34 3
python from_weights.py 38 8 2 6 --timing
python from_weights.py 38 8 4 3 --timing
~~~

The first two arguments always describe the recipient. The final two
describe the source. Each line prints the argmax tokens and the logit
difference between the best and second best at each generation step.
The program continues through four steps even if a newline appears
earlier. Read the answer up to the first newline.

* For the first command, both ordinary answers are 204. The H7 read
  from the source gives 102. H8 alone and the other twelve heads
  together give 204. The M0 write produces 102. Restoring the
  ordinary H7 and H8 reads during that change returns 204.
* With the same left number the program also copies the two prompt
  states at the multiplier and equals sign just after block 16.
  Compare this with changing H7 and H8 on later steps too.
* In block, the two reads change while the input of M20 is restored
  from an ordinary branch. In only, just M20 receives the altered
  input and its residual skip remains unchanged. In direct, M20
  receives only the difference at attention. In subtract, the
  difference is removed from the altered input of M20.
* For timing, take the local isolated comparison from the recipient's
  tens and multiplier, here 3 times 8. Compare the change at 15 with
  delayA, then recoverA. The outputs expected if the model uses the
  new multiplier are 228 and 114 respectively for the last two commands.
  Replacing the tens partial product by 12 predicts 184 for both.

The optional check_weights.py uses the tokenizer files and model
configuration in the same snapshot, PyTorch and Transformers 4.57.1.
It checks an ordinary forward, all 891 prompt encodings and self-swaps.
The full research archive also has replay_full.py for generation and
full_report.py for comparing the saved tokens. NumPy
outputs and GPU references are read separately. Running the scorer
does not require the checkpoint.

## What matched

Every one of the 38,660 recorded four-token sequences matches its
float32 GPU counterpart. This includes repeated controls and failures.
The 14 grid conditions give 35,140 sequences, with 34,419 matches to
the bfloat16 GPU runs. The 11 timing conditions give 3,520 sequences,
with 3,397 matches to the bfloat16 runs. The CPU model and float32
GPU model both convert the same public bfloat16 weights to float32.
This checks implementation agreement. It does not add 38,660
independent observations to the study.
