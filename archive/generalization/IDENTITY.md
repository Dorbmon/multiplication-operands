# Why is it harder to replace a one?

## Motivation and scope

In the Qwen2.5-0.5B long-input panel (ACROSS), a request to transfer
a multiplier d from a two-digit prefix can start from n times 1 or
from n times h with h > 1. For each n,d admitting both kinds, take
the smallest available h. There are 208 pairs on 135 left operands.
The two heads succeed 31 times starting from 1 and 124 times from h.
All heads at block 16, receiving d from the very same n times d prompt,
give 36 and 131 successes. The target and requested length are identical.
This finding motivated the following exploration. It concerns situations
where both original products have three digits and d > h.

Possible explanations include different attention weights for 1,
a separate signal for the identity operation elsewhere, or a general
difficulty of changing small factors. Producing n under a perturbation
is consistent with copying but does not by itself identify a copy
mechanism.

## Localizing a dependence across blocks

At every block replace the incoming residual at R with the residual
from either n times 1 or n times h. The program does this independently
at every block so any change made at R by a block cannot propagate
to the following block at R. Other positions respond normally. The
two unmodified reference rows have the same prefix before R. The
transformer has no further direct inputs from the original token at R.
Thus this procedure selects the source for each block's attention
read of R. Verify that choosing 1 everywhere and choosing h everywhere
reproduce their ordinary runs before adding the following treatment.

At block 16 always give all heads the value from the unchanged
n times d. This is the only use of the target equation. The choice
of 1 or h at this block can therefore change the key at R but not
the value supplied at R. The changed query at R itself is irrelevant
because the next block resets its entire residual. Later queries can
depend on earlier ones. Decode all five steps using each branch's own
previous tokens. Score the numeral including newline.

Test all 24 single replacements in both directions. Also switch from
1 to h, and h to 1, at every depth. For a set S of blocks receiving h,
let F(S) be the number giving nd minus the number giving n. Select
i maximizing F({i}) - F(empty) + F(all) - F(all except i), breaking
ties in favor of smaller i. Report votes for nd, n and nh separately
as well as occasions when none fit. Include changes of identities
among individual examples. No new digit labels or model fitting.

## Independent left operands

Before seeing the layer screen, define 152 new left operands as the
three-digit integers less than 500 that do not occur as a left input
in the original three-digit extension or ACROSS. Use h=2. For each n
use every d=3,...,9, for 1,064 requests. No cases are selected by the
model's ability to answer. Original answers have three digits in both
conditions. Compare both sources at all heads and at H7 and H8 alone.
Apply the selected exchange in both directions. Test whether its
effect remains when switching between two starting multipliers other
than 1 (2 vs 3 when d > 3). Also use the originally selected read with
no extra exchange and score ordinary clean runs. Use the same test
metrics and intervals clustered by n. We will disclose other diagnostic
comparisons as follow-ups to selection.

## Extension to a recurrent architecture

After the two small models' ACROSS runs, and before looking at either
model's block selection, extend this experiment to Qwen3.5-0.8B. It too
shows a large difference between starting with one and starting with a
higher factor. Use the same ordered rows, scoring and selection, with
block 15 in place of block 16 and H0,H3 as the pair. Resetting R still
isolates the effect of which R is supplied to each block. A recurrent
block can carry that information forward to later *positions* through
convolution and the recurrence within the block. It can also reach other
blocks through writes at those later positions. Swapping R at the entrance
to a recurrent block bundles all these effects. No KV-cache shortcut
is used. If a recurrent block is selected, the screen cannot by itself
identify which local operation is responsible.
