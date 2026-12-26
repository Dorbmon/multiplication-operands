# How does a past write change the units digit?

In the original demonstration set of the [reset experiment](RESET.md)
the answer begins with the requested two digits in the same 502 cases
for Keep and Reset. Keeping M32's donor write at the equals sign
throughout the rest of generation gives 112 exact answers, resetting
it after the choice of tens gives 383. We designed this follow-up
after seeing those results. Neither set of questions is new.

## Which positions can transmit the effect?

Use the two earlier trajectories that generated identical first and
second digits. At the third prediction the prompt includes the equals
sign E, the generated hundreds H and tens T. No correct answers are
provided. In the two histories all positions before E are identical.
At the input to block 33 only E can differ. From then on H can also
change as a result of reading E. There is no lookup module after 32.
Thus every change reaching T in the units calculation must first pass
from E to T or from E to H and then H to T, through some of the
remaining attention and recurrent layers.

Make one binary choice of the entire input vector at E in each
block 33 to 39 and at H in each block 34 to 39. Choices are between
the saved Keep and Reset trajectories, not between separate donor
questions. The computation at T stays live throughout. Evaluate all
8,192 choices, including the two intact endpoints. This enumerates
the last reads into T. It does not decompose how the information
first reached H or imply independence of these inputs. In particular
the effect of E and H in one recurrent layer may depend on both.

## Outcomes

Use both demonstration sets and all 147 groups of four requests.
Compare the next token with the desired units digit and the donor
units digit, both on the full panel and after requiring the correct
two-token prefix and successful controls. Give results of restoring
E alone, H alone, both, each single input and each single omission.
Compare the two routes at T with a four-cell interaction contrast.
Give the average gain across every order of restoring the 13 inputs,
including negative contributions. Compute the distribution of
outcomes over subsets of each size. Select the best subset of each
size under the original demonstrations, breaking ties by smaller
binary index. Reuse it unchanged on the second layout. Resample
whole left operands for paired contrasts. These measurements concern
one query. The four-token outcomes of Keep and Reset are reported in
the previous experiment.

## Implementation checks

Replay the third prediction from the same generated tokens and
original batch layout. Compare all digit and newline logits and
full-vocabulary winners with the saved trajectories. Reuse identical
partial computations at T. The layerwise choices in the prefixes
are fixed independently of any earlier choice at T. For efficiency
we can pack distinct T computations in the same tokenwise MLP call
and reuse the same keys and values before T at the final short
attention layer. Compare with whole-sequence native layer calls
for both endpoint states and sampled mixed states. Report the
number of such comparisons. Require agreement of the two endpoints,
including logits, on every request.
