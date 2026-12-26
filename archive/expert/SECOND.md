# How do late sites reach the second digit in Qwen4?

## Motivation

We already saw the continuation results for the original demonstrations.
Given the actual first token from Both, changing the expert alone produces
the joint run's entire continuation on 2,698 of 2,786 requests. The
convolution edit alone gives 1,297 matches, close to supplying the same
text with neither intervention (1,282). This leads to a different
question about the two sites. How does their effect reach the next
prediction when the text is held fixed? We design the following test
before scoring the new-prefix continuations.

## A complete set of paths for this fixed query

Retain all 2,786 assignments per prefix. Give every run the actual
first token of the joint assignment, whether or not that digit was
requested. Denote the equals position by E, and the following position
by T. The network predicts the second token from T. At the end of
block 32, the only difference caused by the expert edit X is at E.
Inputs before E are identical throughout. Token-wise MLPs, mixers
and residual connections cannot transfer the change from E to T.
The only operations left that can do so are the token mixing operations
of blocks 33 through 39. This is a statement about effects of X here,
not a complete list of inputs used to multiply.

In each of the seven blocks choose the input state at E from the
ordinary or the X run. This is one binary choice per block. Only T
carries over the effects of earlier choices. At the entrance to block
39 the source for E can also include V, the change to the contribution
of the preceding R position in the value convolution of block 38 at E.
That change can affect T in two ways. It can change the recurrent state
in block 38 before the update at T. It can also change the state at E
supplied to block 39. Use two independent switches, one to give
block 38 the altered convolution at E and the other to choose the
corresponding run for E at block 39. At 39 select the appropriate
joint state for any combination of X and V, without adding or
interpolating the signals. Interactions within a read are retained.

Enumerate all 2^9 = 512 choices. Every setting uses the current
sequence length, the original history and the same bfloat16 backend
as the recorded continuation. Within each evaluation choose whole
pre-block states at E. All positions before E and the history visible
at T stay unchanged. Recompute the entire block including its MLP,
router and output mixing. Reuse an output only up to the point
where two choices first differ. Check the state at E for invariance
to the choices affecting T. The Text, X, V and Both corners must
reproduce the previous next token over the full vocabulary and all
ten recorded digit scores exactly.

## Reading the outcomes

Record every chosen token and all ten digit scores. Count exact agreement
with Both on all requests and on those where Text and Both disagree.
Report the effects of enabling one switch alone and of omitting it
from the full assignment. Also measure how often flipping each switch
changes a prediction over all 256 settings of the others. A frequently
altered prediction need not be arithmetically correct. Include a
score-based comparison of the logits for the Both and Text winners
on examples with two distinct digit winners. Endpoint disagreement
defines that subset, so report unfiltered comparisons as well.

For a concise description, among settings retaining at least 95 percent
of changes and at least 99 percent of agreements in the original run,
take the fewest switches, then the most changes preserved, most total
agreements with Both and the lowest mask. Use this same mask for the
fresh demonstrations. The two sets reuse the same requests. Also
report the best agreement by size including every failure of the
transfer criterion. Attribute margin differences by averaging over
orders of insertion. Margins use the two different digit winners,
so this analysis too is conditional. Check the sum against the
observed gap change. All interventions are exploratory.
