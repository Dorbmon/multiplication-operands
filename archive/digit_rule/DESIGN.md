# From isolated reads to an explicit leading-digit score

On the first mean-centered anchors in isolated/ the combined estimates
of mixed terms through M20 produced over 300 correct first digits even
when subsequent layers had their ordinary reference outputs. The
strongest drops came from merging the inputs later than M19 or later
than M20. This motivates an exploratory extraction. It is an approximation
of one readout, with access to fixed activations and the model weights.
It cannot establish a unique algorithm. We report projected scores among
digits separately from the full vocabulary.

## A parameter-free extraction

Use H7,H8 for the right read in Qwen2.5 and H0,H3 in Qwen3.5-0.8B.
Keep all left reads. Reuse both background prompts and both sets of
demonstrations. Center each input on its own mean at the read. At
M20 and M17 respectively, keep the same additive pre-suffix estimate
as in isolated/merge.py. Use its direct path, which holds later
updates constant. After collapsing the constant final normalization
weights into the unembedding, compare scores for the ten digits.
No product label, answer token or target prompt is used to construct
the scores. The scalar RMS divisor has no effect on their ordering
in real arithmetic. Roundoff, excluding non-digits and the fixed
post-merge writes can affect the comparison with the intact model.

Every individual up-times-gate term at the read block through the
chosen MLP contributes a vector of ten coefficients, one function
of the left value and another function of the right value. Its
contribution to the digit scores is their product. Save the tables
for the left operand, the right operand and these coefficient
vectors, allowing the score to be calculated without a language
model. Compare using all mixed terms to just M20, M19 and M20
jointly, M19 alone and each leave-one-block-out. Use the equivalent
choices relative to M17 in Qwen3.5. Check first-token predictions
against full-vocabulary direct replays. Also compare losses in
actual joint read effects across the two anchors and prompts.

## Compression at the level of individual channels

Subtract each activation change's mean over the 30 development left
operands or nine right digits and absorb all resulting constant and
one-input terms in the additive tables. Rank the two products from
each channel together by the mean squared length of their combined
contribution to **digit-centered** scores on the resulting 30 by 9
development grid. The weights are never optimized. For the original
24*5 prompt keep the ranking frozen for all other prompts. Use the
same rule in the other model. Test 1,2,4,8,16,32,64,128,256,512,1024
channels, their complements and a complete additive control.
Report five random channel orderings and the corresponding ranks.
Also remove the first or the second product alone, and repeat
with the best single vector times the product of centered numeric
left and right operands, fitted to development scores. All trials
use the 398 ordinary three-digit targets with held-out left tens.
Report separately on two-digit answers and make clear the restricted
domain matters. Include direct scores by leading digit. Check that
the centering preserves the full calculation. Preserve the sparse
rule as a self-contained example with a command-line interface.
