# Where does the interaction between query and key arise?

In the first 208 requests in FACTORS, switching the query in block 16
alone reduces transfer. Switching it last increases transfer. Of the ten
pairs of factors the largest mean second difference in that screen was
K and Q (+15.7 percentage points). The two directions of KEY also show
a larger key effect on the attention log odds in H7 and H8 when the
query comes from n times 2 than when it comes from n times 1. We know
these geometry results on both larger panels. This is an exploratory
mechanism test. It is possible for the dot product, softmax, value mixing,
later nonlinearities or even the success threshold to create apparently
similar changes in transfer counts.

## A mathematical restriction

Run on all 1,064 and 912 queries in FACTORS (1 vs 2 and 2 vs 3).
Hold the three remaining inputs C,S,L either all at a or all at h.
Keep the value v_d fixed at R. The two queries q0,q1 and keys k0,k1
from the two matched histories use their actual rotary positions. Keys
refer to R. Write u_ij for the attention log odds on R in one head at
one position, p_ij for its probability of attending to R and z_ij
for its output before projection, where i chooses q and j chooses k.
For each mixed difference D, use Df=f11-f10-f01+f00. With all other
keys held fixed we have

    Du = (q1-q0) dot (k1-k0) / 8.
    z_ij = p_ij v_d + (1-p_ij)B_i

where B_i is the renormalized average value at the remaining positions.
Test the identity numerically and keep the first-query results for
all 14 heads. No logit or token from the desired answer is used.

## An intervention at each of three different scales

Run all four corners on each background. To eliminate the interaction
at one corner change just 11, subtracting Du in log odds, Dp in
probability, or Dz in the head output. Repeat changing just 00 on
the same background. In either case the second difference vanishes
at the selected scale on a common history, up to rounding. Recompute
every counterfactual on its own generated history. Add the predicted
change in the head output to the actual bfloat16 response in float32
and round once. This preserves any native rounding residual. The
probability adjustment can leave [0,1]. Treat it as a change to a
vector contribution and record excursions. The log odds adjustment
always gives a valid attention distribution. A zero mixed difference
at one scale need not remove the interaction at the next scale.
Measure departures between manual and native head outputs. Use
actual corner edits as controls. Check that a no-change replay of
the correction preserves all tokens and digit and newline logits.

Run the edits in all heads, H7, H8, H7+H8, their complement and H11
(the head with the largest first-step mean Du for 1 vs 2). Check
first-query-only and later-query-only edits for log odds and head
outputs in all heads. Use strict integer and newline matches. Contrast
loss when the mixed term is removed to the reference corners. Report
the remaining second difference in exact answers. Resample by n with
10,000 paired draws. These choices compare specific scales and
backgrounds and need not give a unique attribution of an interaction
among components.
