# Does the same interaction recur between actual messages?

The JOINT and MIXED analyses used averages, sometimes specifying
impossible digits. The natural donor test in LAG and DISENTANGLE supplies
both signals from an actual second equation with the same left input.
We saw the overall effects of the four assignments, including the excess
over adding digit logits, before designing this comparison. The hypothesis
is that the three main contributions seen with development means (A38,
M39 and the final readout) persist with these donors. The relative sizes
can change. Keep all 1,318 ordered contrasts under each demonstration
set and apply the same cuts and the same four-write allocation. Require
all four endpoint scores to agree exactly with DISENTANGLE.

## Which part of the final readout?

The excess in MIXED attributed to the final readout can come from
normalization, changed mixing coefficients or arithmetic precision.
Compute the same margin contrast between X + V - original at the last
state and X + V - original in logits. Use the digit unembedding,
the actual normalized streams and their sigmoid weights. Interchange
the four RMS factors and the mixing coefficients separately between
the recipient and each of the three other states. When holding both
fixed the map is linear up to rounding. When holding just one fixed,
use the remaining factor already computed in that branch. Thus a gate
change includes any effect of normalization on that gate. Average the
two orders of reinstatement. Check bfloat16 margins against the model,
and exact recovery of the measured excess after summing with the
both-fixed term. Also repeat using the additive state as anchor.

## Why can a write have opposite direct and total effects?

In MIXED omitting the mixed write at M38 reduced the margin even though
its contribution among four recorded writes was slightly negative.
Remove it, let A39 and M39 respond, then measure three changes between
this run and the intact joint assignment. They are the immediate
change after M38, the ensuing change in the A39 write, and that in
the M39 write. Add any subset to the final state of the removal run
and apply the exact readout. The three contributions averaged over all
orders sum to the observed effect of keeping M38's mixed write.
Reinserting only the immediate change holds A39 and M39 writes fixed
at the ablated values. Leaving only that change out holds them fixed
at the joint values. Both contrasts evaluate direct readout for this
specific intervention.

These two follow-ups include the same synthetic digit assignments and
the natural signals. They investigate a pair of sites chosen for strong
effects. No assumption of a complete circuit or unique attribution is
made. They do not require generalization to unexamined operations.
