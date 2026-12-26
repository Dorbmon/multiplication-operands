# What does the key at block 16 change?

## Question

In Qwen2.5 the block 16 exchange has the largest two-way score in
the 208-pair layer screen. If the value at R is fixed, the effect
of this exchange can only pass through the key. Use the same right
entry as before for the value. Does changing the key change the
weight on that entry in H7 and H8? Could the effect instead arise
through shifts in weights on *other* values?

## Before inspecting the new key runs

Use the 208 discovery pairs, all 1,064 test cases (1 vs 2) and the
912 comparisons (2 vs 3) of IDENTITY. These are follow-ups to the
layer selection, with the same prompts and scoring. Use the Transformers
4 cache code independently of the all-block screen. Analyze differences
on the overlapping conditions, including effects of batch layout. Both
directions are important. Report outcomes nd, na, nh, other using
every case and on clean cases. Index the starting factors by a and h,
a < h < d. Compare to the original n times d. No use of its answer.

At R give all block 16 heads the value from n times d and keep
the state and output at R unchanged. Now exchange the key at R
between n times a and n times h. The inputs earlier than R are
common. Measure the native bfloat16 attention operation with the
new key and compare with a computation of the following formula,
using float32 for the score changes and casting the head output
back once. For a fixed history and query, denote the old and new
weights on R by p and q. Let B be the attention-weighted mean of
the remaining values after normalizing over just those positions.
The change in the pre-projection head vector must be

    (q-p) v_d - (q-p) B.

The read of d is fixed before this decomposition. Test the two
terms separately and together in all heads, in H7, in H8, in
the pair and in the complement. Also partition B into the three
left-digit positions and the other positions. The terms alone do
not respect the sum-to-one constraint. They test how much each
part contributes and cannot identify a native head working in
isolation. Vary whether the new key is supplied at the first
query or at subsequent queries. Test one head at a time, including
all heads outside the selected pair. Report all 14 single-head
outcomes. Supplying the original key instead of changing it must
preserve the tokens and digit and newline logits.

Also use the other starting factor's key **without** changing the
value in ordinary n times a and n times h, and the key of one in
a clean n times d question on the pairs where a=1. Count retention
and whether the answer associated with just the key appears. This
is a test with a competing operand at the value position, without
a separately injected value change. A failure of a key alone to
impose the answer n weighs against identifying it with an autonomous
identity instruction. It cannot establish that the signal never
contributes that way.

At the equals sign save the right-position weights, log-odds changes
and norms of the terms in all heads for each request. Compute paired
intervals resampling n and check both directions. No assumption of
additivity of effects on final tokens.
