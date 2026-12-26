# Testing the arithmetic content of the block 20 write

The first-digit scores of the Qwen2.5 M20 write in the synchronized
multiplier experiment varied smoothly with the product. Looking at the
old held-out records, a least-squares fit in the same data with two
harmonics of the product divided by 1,000 explained .697 of centered
digit-readout variation, against .687 for categorical means. These
scores included repeated recipients. They motivate an exploratory
test on ordinary equations with train/test separation. The test uses
no held-out response or label to define the intervention.

## Predictions

A response continuously tracking the product at the current decimal
scale could contain information about digits after the current one.
A response specifying only the current digit would carry no such
information within a digit class. Use one ordinary equation per
input, excluding the demonstrations. Use the three development tens
2, 5, 8 in the three-digit grid to fit a linear model of the M20
write. The predictors are the first two sine and cosine harmonics of
a number with period 1,000 at the hundreds query, 100 at the tens
query and 10 at the units query. All three queries use the ordinary
correct prefix. Also fit the same harmonics evaluated at the middle
of the current digit bin, or at a random relabeling of the ten bins.
For the units digit take the bin origin instead. Compare the variation
explained by these fits against an intercept-only development estimate.
Separately report scores in the span of the ten digit unembedding
contrasts and on residuals with their digit-class averages removed.

Use the fitted maps to test a change of response at a single query in
the native network. Decode the fitted coordinates by least squares from
the current response, preserve the residual orthogonal to those
coordinates, rotate by the angles for +1 and -1 digit, then write back.
Equivalently, if x is a centered write and B contains the fitted row
directions, add x pinv(B) (R-I) B at this query alone. R acts on row
vectors and uses each harmonic's own angle. No counterfactual input,
unembedding optimization or digit label from the test equation is used.
Measure both directions with full-vocabulary argmax under the unedited
prefix. Include the untouched run, zero offset, a change by half a
digit in each direction, the categorical fit, relabelings and fits
with one rather than two harmonics. A digit-only shift could indicate
an operation on a continuous code, a discrete logit change, or
interaction with the unchanged residual.

## A stricter prediction within the digit class

A change of 50 in the product can change the hundreds digit or leave
it alone. The distinguishing feature is the remainder modulo 100.
A change of 5 tests the same distinction for the tens digit. For
example, 230 should change its first digit only for the negative shift,
whereas 270 should change only for the positive shift. For both half
and whole steps require valid three-digit answers with the same earlier
digits for both directions, and an unedited exact answer. Report
both-correct counts as well as the rates among the upper and lower
halves. Calculate accuracy balanced across halves within digit, where
a function only of the present digit cannot exceed 50% on the two-way
half-step criterion. Check whether changing only M20 is enough to
cross the boundary in the right direction. Retain failures and compare
to the predictions under a negative angle and a change by both whole
steps. These interventions test a geometry of one frozen write. They
cannot show that upstream layers use a Fourier algorithm.

Include a fit using just the ten unembedding contrast directions as
responses to the ten category angles. Fit each ordinary, categorical
and relabeled model in write space. Check whether a relabeled
whole-step change predicts the new digit in its own order as well.
These are positional tests at an unchanged prefix. A changed token
can make a subsequent prefix invalid and is never fed back as evidence
for the other positions.

## Keeping the present digit fixed

The two-harmonic fit gave a partial shift of the first decimal
digit, but the categorical fit marginally outperformed the
continuous one on the paired half-step test. Use ordinary responses
to test a different hypothesis. Can the amount left after accounting
for the current digit change another run's preferences, even when
every visible digit through the current one is the same?

For each complete decimal prefix through the present digit, choose
one development equation with that same answer prefix and product
nearest the midpoint of the remaining interval. Break ties by
input order. Use it as a common recipient for all evaluation
equations with the prefix. Generate comparisons for hundreds and
tens. At the single current query, transmit the donor's MLP write,
keeping the residual skip and all earlier states original. Measure
its full-vocabulary preference at the current query and the next
one on the common correct prefix. Neither query sees the next digit.
Run M16 through M23 separately. A last-layer change can have no
effect at the next position. For M20 also hold M21 fixed at the
current query, interrupt the three reads at B22 at the next one,
or restore all other later attention responses at that query. Separate
the component in the span of the digit-readout contrasts and its
complement. Include an interchange of the same query in H7 and H8
and a transplant of just the residual after B16. 

Compare two sources on this same recipient. Require the same current
digit including all earlier answer digits and opposite halves of the
remaining interval. The larger product must have a smaller left input
and a larger right input, or the reverse. Report these directions
separately. At the present position (digits 1 to 8), test whether
the larger product gives more support to the digit above versus the
digit below. At the next query, test if the two donors give relatively
greater support to their respective next digits. A tie scores half.
Check exact choices at both steps. Count a successful paired change
only if the common digit is intact and each new next digit is the
donor's. Also count the number of distinct donor equations, and
include all unfiltered pairs. These are dependent comparisons. 
