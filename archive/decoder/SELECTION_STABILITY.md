# Are the small sets of connections stable?

The [original search](CUTSET.md) pooled four prediction steps.
Three-digit products require four steps including a newline.
For shorter outputs this can include a prediction after the
terminating newline. The first eight choices were all in block
16. With eight reads, the next best set on the same criterion
is within 0.04 percentage points. We designed the following
check after observing those development scores.

Recompute every set of 16 position choices at each head, in both
demonstration layouts, on the same 261 development equations.
Stop the measurement at the first generated newline in the
independent calculation, counting that prediction. Never use the
arithmetically correct answer or length. Check the original
untrimmed trajectories and totals against the original search.
Save the contributions summed over the nine multipliers at each
of the 29 left inputs, through the last relevant token.

Compare the best sets of four and eight connections with the
original choices, by layout. Repeat the choice 1,000 times per
layout, resampling the left operands with replacement, using
identical draws for both layouts. Report the frequency of each
selected connection, how often the set exactly matches the first
study, and how often all selected connections lie at block 16.
Condition on the same bank of means. These are measures of
stability of a selection rule, not additional transfer experiments.
