# Qwen4, block 32, expert 135

The opposed-donor results for the first 192 cases in the subset study
suggest more control over the first digit from expert 135 than from
any of the three other tested groups. Its SiLU-gated MLP has 512 channels.
The tests below follow up on this observation. They reuse the equation
domain and some prompts. They are exploratory. Use the ordinary model
on short prompts with no answer tokens. An intervention occurs only at
the equals sign in one routed expert. Keep the route, its weights, the
shared MLP and the residual paths at their native settings. Subsequent
layers run normally. Score only the first digit. If an expert is absent
from the native route the intervention leaves that case unchanged.

## Does a small subspace convey information about the first digit?

Compute all 613 three-digit multiplication prompts in the original
format. Use the 215 development equations with first left digit 2, 5
or 8 to obtain class means of the activation before the original down
projection, grouped by the leading digit h of the answer. Center the eight
means and take their rank-seven span. Keep the original means and bases
in the alternate prompt too. Exclude the two original demonstrations
as in the rest of the project. The alternate prefix has three examples
and does not include evaluation equations.

Pair evaluation equations with the same left operand and different
first digits of the answer. Exclude unordered pairs from the 200
right substitutions and the b-to-d contrasts of the 606 opposed cases.
Use both directions of all 659 remaining pairs. These are new pairings
relative to those tests. Individual equations recur throughout this
work. Require both native leading digits to be correct. Report raw,
one-way and reciprocal counts. Use full-vocabulary greedy predictions.

Exchange the entire activation vector of 135, its projection onto the
seven directions and the complement only. At the activation level also
test matching the full change norm. Use the span of means for the
following other groupings as controls: the ten tens digits of the answer
are not equally represented, so use all ten tens digits and take the
first seven singular vectors. Also use the multiplier, the carry,
and the leading digit with five independent permutations of the labels,
keeping the same maximum rank. Compare the top seven principal components,
one continuous product direction, a single direction for h, and five
random orthonormal bases. Test replacing the activation with the donor's
class mean (uses the donor label explicitly), the original class mean,
or the unconditional mean. As a diagnostic of localization within a
subspace, rank individual coordinates by the standard deviation of their
class means. Test allowing and blocking the top 1, 4, 16 and 64 activations
in the donor exchange. Compare the entire donor edit under gate-only
and up-only changes within the expert. Retain all controls regardless of
performance.

## Which part of the interaction comes from this expert?

On the 918 original additional rectangles, follow the earlier natural
interaction test at E. Use the original activation and exact down
projection for all interventions. Compute the decomposition in float32
using the expert's weights at the four actual input vectors. Write
F(g,u)=SiLU(g)u for the gated scalar vector before the down projection.
At every corner B,L,R,J compute the gate and up preactivations g,u and F.
Decompose the change from the sum O = F_L + F_R - F_B to F_J into three
parts. C is the mixed term from the changes in the two factors. D is
the difference between F evaluated on additive input projections and O+C.
A is the change from these predictions on additive inputs to the actual
F_J. Thus A depends on upstream differences in the fourth prompt. D
includes local nonlinearity in the gate. C and D do not need the joint
prompt. Only A requires it. Use the exact activation from the bfloat16
run as the origin for differences and pass through the actual channel
and expert weighting calculations. Also test replacing the entire
activation by the additive estimate and by the approximation O+C+D
without the roundoff correction.

Use the same 431 pairs of rectangles with matched observed leading digits.
Exchange C, D and A contributions separately, C+D, C+D+A or the entire
activation of 135. Require reciprocal changes of the leading digit in
full-vocabulary predictions. Compare wrong-sign, same-four-digit donors,
size-matched additive changes and random changes. These are effects on
the first prediction in a recipient. The decomposition is algebraic and
depends on the starting corner. A large effect of A may be evidence that
the expert is transmitting an interaction established upstream.

## Numerical checks

Record the grouped expert computation in bfloat16. Verify the gate,
activation, down projection, routing, gated shared path and residual
injection against the native computation. Fixed batch shapes are used
to run blocks 33 through 39. A self interchange must preserve native
tokens and digit logits exactly. The offline program rebuilds the
development fits and controls from the 512-dimensional observations,
verifies the masks, projections, selected examples, predictions and
numerical diagnostics. No model weights are distributed.
