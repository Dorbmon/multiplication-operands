# A calculation with the weights of the selected channels

After the earlier read, interaction and removal tests we have a fixed
ordering of channels. Supplying estimates of the changes in Qwen2.5
blocks 16 through 19 and letting block 20 respond gave more complete
answers on the first panel than supplying the block 20 prediction
as well. In this study ask whether a computation through the actual
connections between these neurons suffices. We have seen all original
Qwen2.5 ordinary results, the first 200 directions in CUT.md, and the
first Qwen3.5 leading-digit substitutions. Treat these as explanatory
tests. We do not select channels on the basis of this new experiment.

## No joint input from the test prompt

Use the same two small checkpoints, two demonstration sets and two
backgrounds per set as isolated/DESIGN.md. Use the original 128 channels
in M16 to M20 and M15 to M17, respectively. Use only E. Start from the
reference prompt with both operand inputs set to their **means** as
in the earlier isolated study. Let L(n) be the separate change of the
left read relative to its mean (both positions, all heads). On the
right, separate the two specified heads, each with its own change
R_h(b) from the mean. Use the same value tables and recipient attention
patterns throughout each background. Freeze attention after this read.

## A closed calculation

Let B be the matrix of 90 left and two sets of nine right changes after
the attention output projection, and the selected down-projection
columns in layer order. Its width is 236. Represent the effect at E
as Bc. The initial c selects a left and two right columns. The remaining
128 entries are initially zero. For every selected MLP in order take
the fixed incoming pre-normalization residual x_i and compute

    z_i = RMSNorm_i(x_i + B c)
    t_i = SiLU(G_i z_i) * (U_i z_i).

Keep the entries of c for earlier layers. Set the new entries in this
layer to t_i minus its reference at c=0. After the last selected MLP,
apply the centered digit projection in digit_rule/DESIGN.md to the
reference final residual plus Bc. No other computations respond.

Reduce this program to inner products **in advance**. For each layer
save a scalar, the vector of x_i inner products with B, and a common
Gram matrix B'B for the change in the RMS denominator. The numerator
needs only gate and up projections of x_i and B, including the gains
from RMS normalization. The output needs ten offsets and ten linear
maps. This reduction uses projections of the weights and no gradient
updates. All terms in the reduction precede the test queries. The
program should be usable on its own without any joint prompt, access
to a model, or a table of answers.

## Validation and outcomes

1. Independently compute the same rule in the original residual space
   and check the scores on all 810 equations. Compare to a bfloat16
   calculation through the actual MLP modules which holds the other
   activations at their reference. At each layer the perturbed input
   to normalization is the reference plus the preceding residual
   change, with native rounding. Also run the actual layers above
   the chosen range on the resulting state. Test the rule's continuous
   displacement through this same suffix.
2. Score on the same 398 three-digit products and 141 two-digit
   products as before. The output of the reduced program uses ten
   digits. For the bfloat16 direct check and responsive suffix take
   the full-vocabulary argmax. Check initial predictions, agreement,
   and pairs of held-out factorizations with equal products.
3. In the original-space calculation compare 8, 32, 128, 512, 2,048
   and all available channels. Keep all other responses fixed. Include
   the variance and shared sets of TRANSPORT.md, and five random masks
   matched to the 128-channel count at each layer.
4. Compare the exact reduced computation to the sum of the two
   single-input responses minus its reference. In a factorial analysis
   examine the effects of varying the RMS denominator, retaining gate
   curvature relative to its tangent, and allowing the product of gate
   change and up change. These modifications are applied at every
   selected MLP. With all three suppressed the score is additive.
   Also test first-order linearization of the whole normalized step.
5. Remove one layer, separate the contributions of the two right heads,
   and test the connection from the first MLP to the final MLP. Cut
   the edge only at the receiving computation, leaving paths through
   the intervening MLPs available. For a restricted version, relay
   the change in the right read only through the first MLP, then
   permit the changes in the first and last MLP and no others.
   Compare to an otherwise identical calculation in which the first
   MLP is disconnected from the last. Do not use an activation from
   the correct new equation to specify a response.
6. Compare the predicted changes in selected channels against the
   actual responses to jointly changing the values in the fixed
   prompt, including centering. Project to digits also. The full fixed
   prompt supplies a comparison target but no formula input.

A negative result here could reflect missing channels, a need for
additional attention, the fixed prompt, approximation or an incorrect
mechanism. Neither success nor failure by itself identifies the
algorithm used by the complete model.
