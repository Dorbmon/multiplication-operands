# How do the earlier reads help at block 16?

In [PARTITION.md](PARTITION.md) we exposed T, U, R from independent
prefixes. In the first run with the original demonstrations, adding
earlier reads to block 16 raised success under both backgrounds from
262 to 467 for token entry and from 253 to 441 for M0 entry. Omitting
16 from the full set left no joint successes. Adding just block 14
or 10 gave particularly large gains in that scan. The following is a
follow-up on the same equations. This plan precedes running these
interventions. It is not a new test sample or an external registration.

## Separate the ways information can arrive

Keep both operands available at 16. Keep neither available past 16.
Hold the sign fixed. As in the earlier test, read from left and right
prefixes that never contain the requested joint equation, except by
coincidence. Permit the blocks before 16 to use the left entries
only, the right entry only, both, or neither. Run these alternatives
from the equals sign onward using the very same generated history
within any intervention.

At the entrance to block 16 for each answer query distinguish

1. the residual skip bypassing attention,
2. the query projection,
3. the self and earlier answer keys and values from E onward.

The third group includes E and the current token, and excludes the
prefix positions for T, U, O and R. Those entries at 16 are identical
in all arms. For each of the three groups choose any one of the four
early computations. Evaluate all 64 choices and decompose the change
in complete answers over all orders of giving access to the left and
right entries at the three sites. All heads in the chosen group can
use the selected computation. After the attention write, let every
sublayer respond to the mixture. Generate four tokens over the whole
vocabulary. Neither the correct history nor any other arm's prediction
is used to choose the next query.

## Where the query goes

Hold the skip and self connections at their original early states and
supply the changed queries in each individual head. Also try each
individual omission from the full early change, restoring a head's
query while leaving the skip and self connections changed. Include
the H7 H8 pair, the four heads H7 H8 H10 H11 and the union with H0
from the eight selected connections. Also provide or remove only the
query change in each of these sets while the other query heads keep
the opposite source. Compare the contributions of the two query
subsets at a common skip and common self entries. Measure losses and
gains on the same equations. Examine early reads only at 10 or only
at 14 in the same three groups, with both operands moving together.

## Checks

Use the 539 test questions and both demonstration sets. Keep both
constant questions. Make the full path comparison in both the token
and M0 entry settings. Compare the four diagonal choices in each
setting with the saved independent run through four tokens, including
past the newline. Compare the single-block checks to the add-one
scan. Check that holding the prefix cache and every answer projection
at the original setting, apart from the chosen block 16 operand reads,
recovers the fixed lower calculation. Use float32, math attention and
no TF32. Report all shared successes and disagreement counts.

A mixed query, residual and self memory can be unusual for a real
prefix. These are tests of sufficiency or sensitivity under specified
interventions. A small effect on complete answers would still allow
changes to attention probabilities or to the distribution of logits.
