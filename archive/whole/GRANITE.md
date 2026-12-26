# Testing the read prediction in another family

Written on 13 December 2026 UTC before running either Granite checkpoint.
This is a local analysis plan, with no external registration. Nine prior
checkpoints informed these predictions. The two additional checkpoints
are related models and share the arithmetic items with earlier studies.
They provide one new family.

Run both IBM Granite 4.1-3B-Base and Granite 4.2-3B on the same raw
expressions, without chat wrappers, extra special tokens or changes
for the later checkpoint. Use the exact revisions in scheme.py. First
verify that the two-digit inputs and three-digit answers each use one
token and that a newline is a separate token. Verify the score used for
selection against the native language model including logit scaling.

## Predictions

1. On the existing 54 development contrasts the block with the largest
   loss under a one-block delay in replacing the right residual will
   also have the strongest single-block value read. Score each checkpoint
   separately. Both quantities must be positive. Report the gap, all
   tied blocks by count and the margin tie break even in case of failure.
2. Freeze the delay block and the independently selected read before free
   generation. On the 200 test contrasts, the rate of transfer to the
   target product, including newline, will fall by at least 50 percentage
   points from before to after the delay block. The value edit at the
   selected read will recover at least half of the eligible products.
3. The post-block swap of both the right residual and equals residual
   will recover the number token in every eligible contrast. Report
   full-string recovery separately. With one-token numbers this is a
   consistency check. Only the newline needs further computation.

Use all recorded rows, including failures. Eligibility requires both
clean generations to be exactly correct. Report unfiltered counts too.
If a model gives no eligible cases, mark the conditional claims untested.
Do not replace the model, adjust the prompt or move the selected site.

## Fixed analysis

Use recent/panel.py, recent/plans.py, recent/scoring.py and the existing
whole-number engine. The delay statistic is a difference of counts,
ties going to the earliest block. Rank a value read by complete transfers,
then by mean target minus original number logit and finally by earlier
block. The last block's delayed endpoint uses the unedited recipient.
Search individual heads only at the winning read and clamp each MLP
from that block forward. Rank heads as above and choose the MLP leaving
the fewest hits, then the lowest margin and earliest index. Freeze these
choices. Check the two leading heads, their complement, the selected MLP,
200 independently sourced rectangles and all equal-product sources from
scheme.equals(). Keep the existing alternate-prompt test on 99 pairs in
each of five tasks as a secondary analysis. In those tests use the winning
value site even if it differs from the delay site. Explore stability by
resampling left operands. No prediction requires a particular block,
head number or MLP index.
