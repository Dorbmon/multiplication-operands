# Independent check of the calculation with four operand reads

The compressed programs use a small set of MLP channels. Here we also
provide a NumPy implementation retaining **all** MLP channels and all
later heads. This is a replication of the upper-block experiment using
the same measured inputs. It checks the computation from block 16 to the
vocabulary. It cannot validate the separate procedure that prepared the
input tables. The comparisons below were chosen with the original GPU
results known and before running this implementation.

## Computation

* Use the key, value and history tables exported by capture.py for each
  demonstration set. The code runs only the eight blocks from 16 to 23,
  one step at a time, starting at the equals sign. Build each block's
  attention input explicitly from a fixed prefix and the keys and values
  of earlier and current queries in that same block.
* In block 16 allow H11 to use operand-specific keys and values at the
  tens and units of the left number, H10 at its units and H7 at the
  multiplier. Every other input before the equals sign is constant.
  In particular the only available path from the multiplier is H7.
  Only the units entry on the left can use both digits of that number.
  No operand-dependent prompt entries are available in blocks 17 to 23.
* Read all Qwen2.5-0.5B weights for these blocks and the final readout
  from the pinned checkpoint. Convert bfloat16 weights to float32 and
  use float32 arithmetic including normalization, attention, MLPs and
  final logits. Retain the stored bfloat16 rotary coefficients. Use
  NumPy on CPU with no framework code or model implementation.
* At each step use the argmax over all 151,936 logits. Generate four
  tokens, updating the history index using only the predicted digits.
  The comparison stops at the first newline. After any token other than
  a digit use a zero for the next history entry. Nothing after the
  terminating newline affects scoring.

## Validation

Use the test grid of 539 equations for both demonstration sets. Compare
the full sequences against the GPU four-read calculation, including
shared errors. With the original demonstrations also compare all
42 operand reads in block 16, each single omission from the four,
the complement, keys only, values only, just the latest digit in the
history table and averaging the left units over development tens. These
are the existing conditions of the compact input study. Test invariance
to changes of the multiplier after removal of the only right input.

A successful replication would reproduce the contrast across interventions
and agree closely on individual trajectories. Bitwise agreement is not
expected, since this changes precision, library, hardware and batch size.
Keep every disagreement and compare the first differing token's score gap.

## Run a calculation

The two smaller programs in this package work as shipped. For this
higher-accuracy version supply one external file, the original
[Qwen2.5-0.5B weights](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors).
The program checks the SHA-256 and reads the required tensors
locally. It also recognizes the corresponding Hugging Face cache
entry. The weights occupy 988,065,536 bytes plus the header.
Allow about 3 GB of host memory. Use Python 3.10 or newer and NumPy.
No GPU, PyTorch, Transformers or network access is needed for the run.

Run these commands in the directory containing upper_cpu.py.
If the snapshot is already cached, omit the export of Q25_WEIGHTS.

~~~sh
export Q25_WEIGHTS=/path/to/model.safetensors
export OPENBLAS_NUM_THREADS=1
python upper_cpu.py 34 6 --trace
python upper_cpu.py 34 3 --trace
python upper_cpu.py 34 6 --right-at 3666 --trace
python upper_cpu.py 34 6 --right-at 6636 --trace
python upper_cpu.py 34 6 --reads without_7R
python upper_cpu.py 34 3 --reads without_7R
python upper_cpu.py 37 9 --reads add_8R
python upper_cpu.py 37 9 --prompt new --reads all
~~~

The four entries in `--right-at` override the multiplier on the four
successive queries, starting at the equals sign. The previous answer
states remain in the cache. The first two commands give 204 and 102.
Giving 3 only at the first query gives 104, whereas giving it only
at the third gives 202. The predicted number is followed by a printed
newline marker. Any other token outside the digits appears by ID in
angle brackets. Traces always show four steps. Ignore steps after the
first newline.

The trace includes attention probabilities even for inputs held at
their mean. For example the 8R probability is for that fixed entry
unless the selected read set includes 8R. The default has only 7R
available at the multiplier. The last two measurements are the
Euclidean norm of the M20 write before any omission and the gated
activation of M22 channel 3533 before down projection. Neither is a
direct measure of causal impact. The optional `--omit-mlp` sets a whole
MLP write to zero. That intervention differs from restoring a reference
write. Use `--help` for the input choices.

## Results

On 539 test equations with the original demonstrations, the float32
calculation with four reads gets 445 exact answers and agrees with
the bfloat16 GPU reconstruction 532 times, including 89 shared errors.
With the new demonstrations it gets 436 and agrees 535 times. The
all-reads version gets 477 with the original demonstrations. Agreement
can be much lower after removing information. With keys only both
versions get a single correct answer, on different equations.

In the full archive `python decoder/upper_report.py` compares the
recorded outputs without loading model weights. The disagreements
are listed individually in `decoder/upper_summary.json`. To repeat
the NumPy calculations with the actual checkpoint, run
`python decoder/replay_upper.py` in a separate copy of that archive
and then run the report there. The comparison includes a CPU pass
on all 16 ways of choosing one of the two multipliers at each query of
the opening example. Running the replay writes new observations.
