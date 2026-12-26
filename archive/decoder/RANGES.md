# Can a strong single-head edit and a two-head edit succeed in different ways?

This comparison follows the [H7 gain test](../direction_details.tex)
and [the response of downstream MLPs](../follow_details.tex).
H7 with gain 1.55 and H7 with H8 have close success counts despite
different read strengths. We know the earlier success rates and have
studied the equations. The design below precedes measurement of the
channel ranges or their effects in this comparison.

A patch can use activity absent from ordinary computations
([Makelov et al., 2024](https://openreview.net/forum?id=Ebt7JgMHv1)).
We adapt one aspect of a recent diagnostic by
[Liu and Chen, 2026](https://arxiv.org/abs/2609.39243), restricting
individual downstream units to observed ranges. We make a different
choice of reference set and measure complete greedy answers. We do
not compare to an artificially planted pathway. The test cannot
detect unusual combinations of in-range values.

## Interventions

Run all 2,510 changes with the original and replacement demonstrations.
Use four branches for the goal n times d.

1. Ask for n times d without editing the read.
2. Start with n times b. Change only the multiplier value through H7.
3. Use H7 with the earlier gain of 1.55 on its change.
4. Change the multiplier through both H7 and H8 at their ordinary weights.

Use the same equations, generation method and read at every query
as in the derivative comparison. Give every branch its own greedy
history and require digits and newline. Include the unaltered question
n times b for eligibility. Run all conditions in the same batch.

## Calibration

Separately per demonstration set, use the 208 ordinary three-digit
products in the development set after excluding the examples of both
templates. Keep all predictions, including errors. Each left operand
is disjoint from test inputs. Save each coordinate's minimum and
maximum over these runs. The variable is the activation after the
gate and up product but before the down projection at each MLP in
blocks 16 through 23. Use separate ranges for the four queries,
starting at the equals sign. Thus the ranges never use a test
equation, requested digit, correct answer or correctness filter.

## Main comparison and controls

At each query in every upper MLP, clip each channel to that coordinate's
range, recomputing all downstream effects. Use the same bounds in
the natural calculation, H7, Gain and Pair. Include an identity
clamp using each scalar as its own lower and upper limits. Also
apply the restriction only through block 19, at M20, after M20,
at the first query, at later queries, on the earlier 128 channels
per MLP, and on their complement. Channel selection comes from
the derivative study. Finally repeat the complete restriction with
each interval extended on both sides by half its observed width.

Compare complete free products on all 2,510 changes. Report matched
retention on the subset where the unedited question and goal,
Gain and Pair are all correct before clipping. Compare the resulting
losses on Gain and Pair as the main contrast. Also compare each to
the unedited goal, and report H7 on matched initial successes of all
four. Resample whole left operands for uncertainty. Record excursions
outside each interval and the norm removed at each query on the
untreated trajectories. Use only identical token histories to compare
excursions in these matched groups. An individual channel leaving
an empirical interval can be entirely normal on a new input.

## Additional margin comparison

After observing the larger loss under H7 alone with the original
demonstrations, check whether those successes are closer calls.
Use Four only. At each of the four correct predictions, subtract
the best other recorded logit among the digits and newline from
the winning logit. For each comparison retain cases where the
first method's margin is at least the second method's under three
criteria. Compare first-query margins, minima over each whole
trajectory and finally require the ordering at every step. Selecting
cases by margin leaves open what a change in confidence would do.
