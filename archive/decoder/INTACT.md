# Does the single-channel rescue survive in the original Qwen2.5 model?

The four-head rescue in SCALAR.md identifies channel 3533 as the
largest single rescue among the decoder's 128 retained M22 channels
in the second query. It was first identified earlier in other intact
model experiments. The decoder has a fitted correction, and more than
97 percent of the source channels are absent. We can now test the
specific prediction in the original network with all of its weights.

## Frozen prediction and panel

Use the two demonstration sets and all 539 test equations of PLAN.md.
We have used these inputs in earlier studies. We freeze this procedure
before running the new full-width search. Do not select on correctness.
On the second answer query only, replace the outputs before projection
of H0, H3, H4, H6 at B22 by their means on 261 development prompts.
Use the model's own generated first digits for those prompts and average
with no stratification. In the ablated run restore a single scalar
after the M22 gate and up product but before its down projection, using
the ordinary run. Recompute B23 including attention and use the entire
vocabulary. Predict that channel 3533 ranks first by number of correct
two-token prefixes among **all 4,864 possible restorations** under each
prefix. Report its actual rank, ties and best alternative even if this
prediction fails. Also compare the converse change on every channel
and each channel's removal to its step mean in the ordinary run.

## Checks and path controls

* For channel 3533 use full free decoding for all four predictions and
  check the rank calculation's second token against the ordinary forward
  pass. Record disagreements due to batch layout, including those on
  unmodified baselines. Include the three heads H0, H4, H6, all fourteen,
  and the ten complementary heads separately. Restore every M22 channel
  together, all except 3533, or 3533 alone. Also hold just that activation
  to its ablated value with the heads intact. The attention output still
  reaches the residual skip in all restorations.
* Replace only the cached key and/or value of the equals sign with its
  development mean for the four active heads at this query. Use the
  attention outputs from this temporary calculation and leave the actual
  KV cache intact. The first token must never change. Restore the single
  M22 response under these interventions as well. Use a self patch of the
  equals-sign cache as a negative control.
* Report the first two digits as a prefix, counts of complete answers
  with newline, two- and three-digit products, and rescues and losses on
  the very same examples. Resample by whole left operand. Full-vocabulary
  scoring is important even if the model usually produces a digit after
  one digit. A first rank under a particular cut would not show that one
  scalar is the sole mediator of a head or implements a standalone digit.

## Extending a prefix ranking to complete answers

After seeing the first prompt's ranking and before the other finished,
we added this test. The prefix count upper bounds the complete-answer
count for every single-channel restoration. For the predicted channel
and a strongest alternative, rerun the exact width-16 intervention
group used in the exhaustive screen. Check every winner token against
the archive. Continue from the resulting second digits using the actual
block 23 keys and values for the edited query. All earlier layer caches are
unchanged by an M22 channel substitution. Repeat on the second prefix.

If the leading channel's complete count exceeds every alternative's
prefix count, this establishes the whole-answer ordering at the top
without testing the suffix under every alternative. If it fails, report
the bound and do not claim first rank. The mixed batch layout that
defines this comparison can differ slightly from keeping all four
steps at a batch of 77. We retain the uniform-batch results separately.
