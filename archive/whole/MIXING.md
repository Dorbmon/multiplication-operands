# Is the MLP needed for a read also where the two inputs combine?

This follow-up was motivated by the bfloat16 test in Granite 4.2-3B.
On 200 rectangles, changing the values for both operands at block 34
gave 188 exact new products. Holding M34 at the original write left
four. Adding the changes from the two single-operand runs at M34 gave
188. The last count differs from full agreement on every sequence.
Both Granite checkpoints also showed a large dependence on M34 in the
one-operand tests. These observations informed this experiment. The
test on 918 other rectangles with new demonstrations has yet to be
run for these models. Earlier studies used them in other checkpoints.

## Design fixed before the interaction scans

Use both Granite checkpoints and the same 335 development rectangles
and two test panels as in circuit/SOURCES.md. Each of the four
candidate products and each left operand occupies a single token.
Filter only on the four ordinary answers including newline. Retain
unconditional results too. Compute in float32 with TF32 off. Retain
the original bfloat16 comparison and measure any differences.

Use the block 34 all-head value interventions of whole/run.py, first
left only, then right only, then both. Preserve the original residual
and cache everywhere before the equals sign. With fixed query and
keys the two value changes at distinct positions add exactly in real
arithmetic. Measure the rounding error. In each subsequent sublayer
at the equals sign, compare the actual output on the additive input
to the additive output, retaining the residual connection. Treat
normalization as part of that sublayer and use the model's actual
residual multiplier. Evaluate the complete set of 2,048 combinations
of the six MLP and five attention sources from M34 to M39. Recompute
responses to the altered inputs, keeping previous sublayer outputs
when the residual skips require them. Check the additive and joint
endpoints separately at every sublayer.

Measure exact number tokens over the entire vocabulary and margins
over the strongest competitor of any kind. Final RMS normalization has
a positive scalar denominator, so it cannot by itself change a winner
after folding its learned weights into the output layer. Keep the full
normalization in all scoring. Since the number is one token, the scans
identify effects on the entire number. Score the newline independently
in a second implementation that decodes each selected arm freely.

Compute per-site contributions averaged over every order of inclusion
of these sources. Select the smallest set retaining 95% of correct
joint number tokens and of mean margin improvement over all off on
the 335 development rows, without screening. Break ties by larger
margin then smaller mask. Also report 90%, 99% and best single site.
Report all selected sets regardless of test performance.

In the native replay use the same value intervention at both queries.
Edit writes only at the equals sign. Include the two endpoints, the
development selections, each site alone and omitted, and for each
site removal of the response or of both terms. Compare holding the
M34 write at the original, left-only, right-only and additive outputs.
Keep only the gate by up cross terms as local MLP interactions, or
remove them. Check that these calculations reproduce the same first
token as the complete mask scan for common interventions. Preserve and
report differences if any.

The primary prediction is that an additive M34 write suffices for a
large share of the joint successes even though a fixed original write
prevents transfer. We expect the largest average source contribution
after M34. There is no assumption that all post-training effects
originate in one part of the model or that a linear combination of
representations cannot support the correct product token.
