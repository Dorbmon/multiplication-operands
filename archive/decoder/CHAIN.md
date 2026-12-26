# From the three input digits to a whole response

We know the earlier results on isolated parts of this path. The head
sets, input construction, prompts and comparisons below were specified
before running this composition. No weights will be fitted. All equations
in the test panel have featured in earlier analyses of this checkpoint.

## Question and construction

Can the first MLP, four operand reads in block 16, six later heads and
the upper MLPs work together to generate a product? We remove the need
for exported histories, operand tables and mean activations. The only
learned input is the published Qwen2.5-0.5B checkpoint. The computation
starts at token embeddings in NumPy on a CPU and ends in four full
vocabulary predictions.

Use both sets of demonstrations from the earlier four-read study. The
question in the actual token stream is always 24 times 5 or always 86
times 9. A left branch changes only the first MLP writes at the two
left digit positions. A right branch changes that write only at the
multiplier. Use the embedding of each requested digit plus its position's
ordinary attention output from the fixed question as the unnormalized
input to this MLP. The original embeddings in the residual skip stay
fixed. Follow the resulting change through blocks 1 to 15. The left
units position can see the new tens. The right branch never sees
either requested left digit.

Keep only the block 16 keys and values at T and U from the left branch
and R from the right. Starting at the equals sign the answer branch
uses these at four connections, namely T to H11, U to H10 and H11 and
R to H7. Use both key and value, then the usual softmax normalization.
All other inputs from before the equals sign, and each new input to
block 16, come from the unchanged constant question with the answer
tokens actually generated so far. There is no run on the requested
equation to set up the input, and no true answer string or arithmetic
product is used to generate a token.

After block 16 allow six heads to respond to these changes. They are
H12 in 18, H3 in 19 and H0, H3, H4 and H6 in 22. All other head
outputs at those later blocks come from a synchronized reference with
the constant question and the exact same generated tokens. The eight
upper MLPs are active. Each active head can read its own branch's
earlier answer states. Use the exact operations including biases and
rotations. Discard every other path from the operand branches.
The four and six choices were made in the earlier experiment with
mean inputs. A direct transfer of the choices could fail here.

## Tests

Use the same 539 inputs, with no clean filter. For each prefix and
background run the following.

* Start from the restricted calculation. Compare keeping all upper
  heads live, using all 42 reads at block 16 as well, removing the
  six responses and using only their complement. Check the base with
  the four connections removed and everything else held fixed.
* Remove R's only path, use H8 in place of H7, add H8 or omit one
  left input position. Use keys or values alone. Hold M20 at the
  reference response and also try M20 as the only upper MLP that
  responds. Omit the four selected block 22 heads as a group.
* Cut the link from T to U before block 16 by using the recipient
  tens when forming U, while still supplying the new T to H11.
  Also test the six previously chosen lower MLPs at R, holding the
  responses of earlier attention and the other MLPs there constant.
* Compare exact outputs to ordinary float32 generation under the
  same demonstrations. Report new successes, losses and shared errors,
  and success across both backgrounds. Verify the constant answer
  when no input connection is enabled. Check invariance to the requested
  multiplier when H7's R input is removed, and to the left tens when
  both earlier access to T and its direct link are cut.
* Inspect the example 34 times 6 with a 3 supplied just at each of
  the successive predictions. As in the earlier study, each change
  must preserve the previous generated history. This is an illustration.
  Score disagreements and gains across the test panel as well.

This can identify a sufficient set of paths for particular responses.
The fixed question, shared weights and other terms supplied by the
reference can still be important. It does not establish uniqueness,
minimality or an exact algorithm for all multiplication questions.

## Run one equation

Use the Qwen2.5-0.5B checkpoint specified in [FROM_WEIGHTS.md](FROM_WEIGHTS.md).
The scripts read the same weight file without downloading anything. To
specify another cache location append `--weights /path/to/model.safetensors`.
One or two CPU threads usually suffice for a single question.

```sh
export OPENBLAS_NUM_THREADS=2
python chain.py 34 6 --trace
python chain.py 34 6 --plan p95 --trace
python chain.py 34 6 --plan p95 --right-at 3333
python chain.py 34 6 --background large --demos new --plan p95_live
python chain.py 34 6 --plan constant
```

On the first background the original four reads and six later heads
give 180. The eight reads in the [development selection](SELECTION.md)
give 204. With the same six later heads try `p90`, `p95`, `p99` or
`p999` for 6, 8, 13 or 20 reads. Add `_live` to allow all subsequent
heads to respond. The numbers refer to thresholds on a write approximation.
They do not describe the percentage of correct answers.

`--trace` prints each generated token, its logit lead over the runner-up
and the attention weight for each selected read in block 16. In `8T`
the 8 is the head and T the position. The four digits of `--right-at`
choose the multiplier at successive queries, starting at the equals sign.
The constant prompt and previously generated answer tokens stay in place.
