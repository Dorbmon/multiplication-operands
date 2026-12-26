# Which MLP channels have to respond nonlinearly?

## Motivation

The free decoder in PLAN uses a learned output correction. Even with
1,024 nonlinear channels its exact answers are well below the reference
with all 38,912 channels. Which nonlinear responses matter if we account
for the first-order contribution of every omitted channel directly from
its weights? A successful approximation here would keep the dense
background, the RMS normalizations and the attention softmaxes. It
would not show that a small set of channels can compute in isolation.

## Calculation specified before this comparison

Reuse the four block 16 input entries, six later attention heads,
full residual width and 11 possible outputs of PLAN. Use the original
prefix and the same 261 development equations to choose the expansion
points and the channel order. Use only the reference calculation's own
greedy trajectories. Fill unused histories as in the previous study.
Freeze all MLP quantities under the second prefix. Use the previous
position, history and operand tables for each prefix. No arithmetic
targets, test inputs, fitted output coefficients or model changes
are used for selecting nonlinear channels.

For each layer and step separately let x be the RMS-normalized MLP
input, m its mean, g and u the two linear projections, s the SiLU
activation and D the down projection. The subscript 0 means evaluated
at m. The linear term of the response is

    L = s'(g0) u0 (g - g0) + s(g0) (u - u0).

Every product here is elementwise. There are two exact remainder terms

    A = [s(g) - s(g0) - s'(g0) (g - g0)] u0,
    B = [s(g) - s(g0)] (u - u0).

Use the development mean of the full MLP write, add L D for **all**
channels and add [(A+B) - mean(A+B)] D for the selected channels.
Fold the dense derivative into a matrix per step and layer. Every
retained nonlinear contribution uses its original weights. The mean
term can use the joint inputs of development examples. It is constant
across test equations at a given layer and step. Independently evaluate
the dense formula using the two original projections. Verify exact
recovery with every remainder and check the derivative against central
differences. Also test a tangent through the actual response at m
with no mean offset for unselected channels.

## Comparisons

Rank by squared variation of A+B around the per-step mean over
development inputs, summed over all four steps, times squared row norm
of D. Rank separately in each MLP but keep its selection fixed over
the steps. Primary budget 128 per MLP, 1,024 overall. Also test
0, 1, 2, 4, 8, 16, 32, 64, 256, 512 and 1,024 per MLP. Compare
the same budget allocated by raw activation variation times squared
down norm, the previous pivot order and three random orders. Repeat
the principal edit with just A, just B, or their Taylor approximations
through second order. Retain mean centering for each such change.
Neither B nor the Taylor product by itself separates left and right
operands. This comparison concerns dependence on input displacements.

Hold the nonlinear remainder of each MLP at the development mean, or
use only that layer's selected remainders. Evaluate each layer with
only its own mean write as a separate test. Change the H7 and H8 reads
or disable the six later heads. Check the same choices on the second
prefix, the earlier correction, and the corresponding reference with
every nonlinear response. Use all 539 test equations per prompt.
Report exact answers with newline, first digits, lengths, agreement
including errors with the reference, and paired differences with left
operands as resampling units. Check the full vocabulary on the primary
trajectories. All tests are exploratory extensions on a known panel.
