# Can changing the amplitude give the desired digit?

The two layouts of the opposing-operand experiment are known. Channel
3533 alone favors the donor in both directions much more often than
it swaps the actual tens predictions. There are two possibilities.
The read from the equals sign could change this channel too little.
The downstream map could also favor certain digits so strongly that
no value in the ordinary range can produce those requests.

In the same model and layouts use all 210 development and 398 test
questions with three-digit products. Record the M22 activation on
the model's own first digit, without changing any reads. For each
test recipient use each of the 608 recorded scalars in place of its
own. Leave every other M22 input and response alone. Recompute block
23 and the full vocabulary. Check the unmodified case against the
ordinary predictions and against the diagonal of the substitution
matrix. The only outcome of this test is the second token.

On the two groups of clean pairs with different tens and opposing
operand changes in ORDER.md, compare the actual three-head path with
directly giving the ordinary donor activation. Also ask whether
*any* of the 210 development values, or any of all 608 values, can
make the target win. Allow a different best value for each direction.
These are retrospective existence checks. No target-selected value
is evidence that a model could find it. Separate the extreme digits
0 and 9 from interior targets. When the actual path improves the
score but misses the target, does the original digit still beat
the target, or does a third token beat both?

As a comparison, fix the attention and MLP outputs of block 23.
Then, up to a common positive scale, the digit scores are lines
as a function of this scalar. Intersect the nine inequalities for
each candidate against the other digits over the entire real line.
Repeat after intersecting with the range observed in the 608 inputs.
Check the interval method against all 608 sampled settings. The
result with fixed responses is a bound only on this direct path.
It cannot bound the behavior of a network which recomputes the
last block. Measure how often the live model selects a digit outside
the direct prediction. We expect the observed donor value to improve
on the three-head path and expect many failures even with the full
choice of observed values, especially at interior targets.

These analyses follow earlier results and reuse the same questions.
They are exploratory. Each pair is counted once for two-way tests.

## Follow-up after seeing the amplitude sweep

On each layout 94 pairs can swap both predictions at recorded values
although at least one direction is impossible for the ten fixed
score lines. On individual requests, 382 and 373 such digit wins
are possible. To locate the extra effect, rerun all substitutions
using the same scalar each time. Compare restoring just the last
attention output, restoring just the last MLP output, restoring both,
and letting attention reach the MLP while restoring its skip. Require
the unmodified endpoint to agree with the full sweep, and compare the
case restoring both contributions with the score lines. Report which
requests and pairs still work with any recorded value, and also
whether the same values work as when both responses can change.
Keep all requests and also report the subgroup outside the line
bound. The latter is defined by the result of an earlier experiment.
