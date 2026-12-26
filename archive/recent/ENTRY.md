# What enters the multiplier read?

After examining the original entrance study in these models, we saw a
large difference between Qwen3.5-4B and Qwen3.5-9B-Base. Transplanting
both writes of block zero gave 200 of 200 changes in 4B and none in 9B.
Copying the complete block output gave 200 in both. This follow-up
separates the three terms that make the block output. The models were
selected with their earlier results known.

## Design

* Test four dense checkpoints, Qwen2.5-0.5B and Qwen3.5 at 0.8B, 4B
  and 9B-Base. Use the same 200 test directions with different leading
  digits, first with the original demos and then with the three other
  demonstrations used in the independent two-read test. Keep the block
  and pair chosen from the original development scan in both layouts.
* At the multiplier R use the two ordinary prompts with the same left
  number and different multipliers. Split the block zero residual into
  the initial embedding I, mixer output A and MLP output M. Capture
  each write in the undisturbed prompt. Form all eight combinations of
  (I + A) + M from the two sources, following the original addition order.
  Check exact endpoint equality to each native block output. Replace only
  the block output at R in the original equation. Nothing in the earlier
  computation at other positions changes. In particular the M write is
  always from an ordinary prompt. It does not adapt to a mixed I or A.
* Use free greedy generation through four tokens. Each comparison is to
  the new product with a newline. Record correctness on all 200 and on the
  same ordinary-correct cases across both prompts. For a comparison across
  all four models use their intersection too. Measure conditional changes
  when adding each term to a subset of the other two. Report the mean over
  the six orders, including negative contributions. These are a description
  of this finite intervention family, not intrinsic weights of a circuit.
* For each combination interrupt the change in the value at R in the
  selected attention block. Also run the converse, supplying just that
  combination's value at the read in an otherwise unchanged run. In both
  directions test all heads and the selected pair alone. Keep the R query
  untouched and use only queries at and after the equals sign. To restore
  contributions in the remaining heads, always use a branch with the same
  previously generated IDs and the corresponding original or mixed input.
* Measure the projection of the change in the value onto the full
  alternative minus original change, divided by its squared length.
  Record also the size of the remaining component in units of the full
  change. Use all key-value groups, then the groups read by the selected
  pair, counting a shared group once. Compare the geometric contributions
  with the causal results. A large projection need not guarantee transfer.
* Compare the embedding alone against both writes together in each model,
  the A and M combination against each single write and restoration versus
  supply. Use paired resampling of left operands. The arithmetic grid is
  fixed and these are descriptive sensitivity measures. Keep the batch and
  condition layout identical across changes in a given model and prompt.
