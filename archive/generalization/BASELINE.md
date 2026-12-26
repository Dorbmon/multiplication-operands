# Does a partial-product prediction depend on the equation or the subtraction?

## Motivation and scope

The equal-product comparison in Qwen3.5-9B-Base gives two paired
partial-product hits out of 160 immediately after block 19. Both use
multiplier 4 and donors for 24. The outputs for 88*4 are 272 twice, and
for 93*4 they are 252 twice. Copying the first two digits 24 would have
given 242 in both cases. This motivates a follow-up in that checkpoint
and Qwen2.5-0.5B, where the corresponding comparison has more hits.
These choices use observed data. We specify the new comparisons before
seeing their outputs. Previously used arithmetic inputs may recur.

## A difference between two answers

Write a recipient as (10a+u)b = 10ab+ub. When we add the hidden
difference h(c,d)-h(a,b) from isolated equations, the usual
partial-product prediction 10cd+ub also equals the original answer
plus 10(cd-ab). Changing only the donor cannot distinguish those
expressions. Cross the recipient with the isolated fact we subtract.

Use two recipients such as 27*5 and 45*3, both 135, and two donors
for a third product, say 24. The two high products are 10 and 12.
Replacing the high term by 24 gives 275 in the first equation and
255 in the second. If the intervention instead induces a fixed
increment 10(24-10) or 10(24-12) to 135, the answer will depend on
which fact is subtracted. For each donor change only the left and
right inputs of the isolated negative term, leaving the receiving
equation fixed. Repeat with the other recipient.

For a pair of recipients indexed by i, let y be their common answer
and Y_i = 10cd+u_i b_i. In each of four cells subtract h(a_j,b_j)
and add h(c,d) to the two-digit by one-digit equation indexed by i.
Rows are recipients and columns are subtracted facts. On the diagonal
both rules predict Y_i. Off the diagonal the first rule predicts Y_i
and the increment rule predicts Y_j. Require **both** factorizations
of the donor to give each answer. Count both diagonal cells and then
each complete four-cell pattern (eight generations). Also tabulate
individual cell outcomes, including the multiplier predictions.
Evaluate the off-diagonal contrast both overall and conditional on
success in the corresponding diagonal cell.

The increment pattern can itself arise from a linear additive
representation of the high term. The crossed intervention can put
the model in an inconsistent state. Failure to see either pattern
does not reject internal use of intermediate products.

## Panel and sites

Enumerate two distinct recipients, using tens and multipliers 2 to 9
and units 1 to 9. Exclude either demonstration. Require the same
three-digit answer with a nonzero final digit, positive units
carries and different two-digit high products. Use every third
product with two distinct unordered factorizations in 2 to 9. Require
the original and both new answers to have three different tens digits.
Each donor multiplier must differ from both original multipliers.
Neither multiplier prediction may coincide with any of the three
answers for either recipient. Choose uniformly among admissible
orientations, using a fixed seed, once per recipient pair and third
product. There are 273 cells of this design before choosing the
recipient and the subtracted fact, with only 47 distinct original
answers. Resample by original answer as a sensitivity analysis.

Give each equation the two standard examples. Use the development
read block, 16 or 19. The main intervention is the isolated
difference applied immediately after that block at R and E.
Test the same construction just before the block and one block
later, and at R alone or E alone just after. In the smaller model
also include the other depths, including the embedding boundary.
Keep these comparisons descriptive. Always use unrestricted greedy
generation through newline, with four tokens available. Recompute
the prompt and the entire generated history on every step. Never edit
a generated query directly.

Check all ordinary recipients, local facts and donor equations and
a zero difference in each batch. Apply the same difference to each
isolated local fact and check for its isolated donor product as a
separate calibration. Count all trials and ones where both recipients,
both local facts and both donors have correct ordinary answers.
Include the effect of reversing the factors of the local fact in
place of the target, keeping the local product constant.

## Specificity of the two examples

For p = 24 and b = 4 test all eligible n with the same numerical
restrictions on a,u,ub,ab and nb. Exclude ab = 24. Include the
two motivating instances. Use all four ordered donors, including 6*4
which keeps b unchanged. Require 4*6 and either 3*8 or 8*3, then
all first three, then all four. Report individual outcomes on the
motivating cases separately. An effect that requires one particular
operand order is weak evidence for a reusable high term.

## What would the first generated digit explain by itself?

Added after viewing the Qwen2.5 baseline table and before viewing the
9B follow-up. Most of the paired partial-product successes in the
smaller model require a different first digit. For each of the 144
distinct two-digit recipients, generate the next three tokens with
no activation intervention after each possible first digit. Also
generate the original answer. Use the same total forward batch
dimension as the main comparison. Verify the clean histories and
the final-boundary intervention in the smaller model. At that last
boundary the final prompt position can change the next token but
there is no further attention to transmit the edit to subsequent
queries. It therefore predicts exactly the suffix obtained from the
token alone.

A text-only reconstruction of a paired success requires both
interventions to have generated the requested first token. Then
it uses the ordinary continuation of that digit. Count gains and
losses against retaining the prompt edit at later steps. Report
both the unchanged and the changed hundreds digit on the primary
diagonal comparison. This is a check for the contribution of the
edited prompt states after the first digit. It does not identify
a high product as the source of that contribution.
