# How does the change at expert 135 reach the digit logits?

The initial expert run suggested an effect that weakens with the distance
between leading digits and a large difference between swapping all activations
and swapping a projection onto class means. This follow-up uses those same
comparisons. It cannot supply an independent replication. Compare the same
interventions across all 659 new pairs, in both directions, with both the
original and the alternate examples. Use no answer tokens or activations
from later queries. Match the full edit and unchanged prediction, including
the ten recorded logits, exactly to the previous experiment. Require all
endpoints to be correct on their first prediction. Analyze changes as well
as exact transfers, grouped by digit distance.

## Downstream components

The gated residual layers keep additive skips in four parallel streams.
Through the end of block 32 only the routed contribution of expert 135 is
different. For the seven remaining blocks, each attention and MLP update
mixes the residual into a single normalized vector for its input and computes
four scalars to multiply its output before addition to the skip. Restore
the **input and injection weights**, after normalization and gating,
of selected updates at the equals sign to the recipient states. Pass the
current skip through unchanged. Check equality of the raw module output
with its ordinary value at every restored site. No earlier token is edited.
Apply the original vocabulary readout and its final learned mixer.

Test all later updates active, all fixed, all attention fixed, all MLPs
fixed, deletion of each individual update and allowing each update on its
own. Here deletion means deleting its response to the earlier edit. The
original update is still present. Compare with an additive analysis after
the final block. Add only the change in the block 32 output to the ordinary
final residual. Conversely, subtract that change from the edited final
residual and keep all subsequent responses. The difference is computed
in float32 before returning to the native bfloat16 readout. This last
diagnostic omits repeated bfloat16 rounding during residual addition.

## Explicit direct path and an intervention in activation space

For a recipient, hold fixed the input-dependent factors in the final
mixer. Its output is a mean over four streams of an RMS-normalized
residual times a learned sigmoid gate. Multiply the digit rows of the
unembedding, the final per-coordinate multipliers, the four scalars for
adding the expert output to the residual at block 32, the expert's route
weight and the expert's down projection. Center the resulting ten logits
over digits. This gives a 10 by 512 **linear** map A, without any fitted
parameters. A times the difference between two activations predicts a
direct change in relative logit values. The calculation ignores the change
in the final gates, RMS factors, later updates and numerical rounding.
Compare individual maps to the mean on 215 original development equations.
Evaluate signed changes in donor versus recipient margin. Compare their
prediction against full activation exchanges and against the final change
alone. Report root mean squared errors, correlations and means. Also
report results by leading digit distance. That distance is correlated
with differences in multiplier and product.

Project the activation change onto the row span of the mean map, rank
at most nine, or its orthogonal complement. Compare both with the full
edit, also after norm matching within the 512 activations. Include
five independent random bases of the same rank, projection onto the
line in this span corresponding to the donor-minus-recipient logit (an
oracle using labels), and the remaining part of the row span. Score
these interventions with all later updates active. Test using the
same development mean under both prompts. No fitted split or label is
used to choose the readout basis. The line intervention uses labels
and cannot demonstrate a natural transfer.

## Is the score change additive?

On the original prompt the mean increase in donor-minus-recipient margin
from swapping the leading-digit span and its complement separately summed
to less than half the increase from swapping the full activation. Localize
this difference by letting later responses run through successively longer
prefixes, adding all remaining ordinary injections with native bfloat16
arithmetic. Evaluate the resulting final states with the real final mixer
and full-vocabulary readout. Require exact agreement at both ends with
the corresponding separate runs. At each step compute the donor logit
minus recipient logit and the quantity

    I = margin(full) + margin(base) - margin(first) - margin(second)

using the mean span and complement as the two changes. Measure the same
contrast for two controls using the fraction a of change energy inside
the span in each example. For d = z_donor - z_recipient use a d and
(1-a) d. Also use x = a d + sqrt(a(1-a)) norm(d) r, where r is a random
unit vector perpendicular to d. Set y = d - x. These latter changes are
orthogonal and have the same two lengths as the measured split. Use five
draws with the reversed difference assigned the negative change. Monitor
the result under new demonstrations. A peak at a particular update would
indicate a change in the readout effect when allowing that response and
can include the influence of all earlier changes and the final mixer.

## Small classes

Only one development prompt has leading digit 8. Report a sensitivity
test excluding every pair involving that digit, with the original
rank-seven basis and with a rank-six refit using only means for digits
1 through 7. Test full, projected and complementary changes at both
norm settings. The class used for this exclusion was identified from
its low development frequency after the initial comparison.
