# Why is the right operand associated with head 7?

A query can specialize by choosing a token, by mapping the value of
that token to the residual stream, or both. The value of the right
operand is available to H7 through H13. The comparison in COMMON.md
already tells us how well their changes at E align at two fixed
strengths. The output weights show a similar pattern. We have seen
transfers under the natural weights and pooling H7 and H8 onto
each of those heads. We now fix the following additional comparisons
before evaluating other maps with redirected attention.

For each of the 2,510 substitutions and each prompt layout, start
with the ordinary recipient and the actual difference v in the
block 16 right value. At each query beginning with E, use the
recipient's attention coefficients on its current predicted history.
Let x be the usual change from H7 and H8 together. Compare

* the change made through each single head h at its own attention
  probability on R,
* the change made through each h at the sum of the H7 and H8
  probabilities on R,
* the same pooled changes scaled to the length of x at this query,
  with either sign.

The pooling supplies a coefficient and leaves the existing write
untouched. It is not a change of the softmax distribution. Compare
all seven heads. At matched length we predict more transfers through
H9, H11 and H12 than through H10, and more through H13 with reversed
sign than with positive sign. A positive result would separate the
ability to use a multiplier update from spontaneously attending to R.

Can we obtain a direction without either W7 or W8? Normalize each
of W9 through W13 to unit Frobenius norm. Use the leading principal
axis through the origin of these five matrices, oriented to agree
with W9 and scaled to its original Frobenius norm. Try both signs
under the same comparisons (no native attention). This controls
which output weights are used. It still takes the H7,H8 probabilities,
and the matched condition takes their lengths as well.

As a further control replace both output maps by the common part
of every unordered pair among the seven heads as defined in COMMON.md,
applied to v at the pooled strength and at matched length. We do
not select a pair on test outcomes. Report all 21 pairs.

## Ordinary multiplication under redirected reads

Also test all 539 ordinary equations without a donor. At each query
take v to be the question's right value minus the same development
mean as in COMMON.md. First remove x from the ordinary attention
write. Then add back the pooled or matched change through each
single head or the principal axis. Include both signs at matched
length, restoring x, and no restoration. Test whether other maps
can supply useful information about the actual right operand.
This uses the current equation and a fixed development value. The
correct answer plays no part in the intervention.

In both tests, decode freely over the vocabulary and require an
integer and the newline. Report raw and eligible substitution counts.
Use the same cases and resampling as COMMON.md. Treat tests motivated
by the earlier effects on this same grid as descriptive.
