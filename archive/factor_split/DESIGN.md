# Can one read send two multipliers?

Motivated by the limited paired success of the 16 whole-head and time
assignments and by the rank-eight digit code in Qwen2.5-0.5B. Test
complementary subspaces *at the read*, before changing any downstream
state, with free generation at test time. This is exploratory. The same
arithmetic facts, including the test left inputs, occur in earlier studies.

## Matched reference rules

For n = 10a + u change b to d. For s = 0 and 1 define the high term as
10(a-s)b and the low term as (u+10s)b. In either decomposition both sum
to nb. Change b to d in just the high term, then in just the low term.
For s = 0 this is ordinary digit multiplication. For s = 1 the two
predictions are different, although changing both terms gives nd.
Take the subset of the previous head assignment grid for which all
six possible products (both intact and four hybrids) have three digits
and six different tens digits. The last digits of nb and nd must also
differ. These restrictions rule out copying or splicing the two intact
answers. They give 382 directed comparisons inside the development left
tens 2, 5, 8 and 672 on the remaining left tens, after excluding both
demonstration facts. Use the same data and settings for both hypotheses.
Train on the matched panel, then report unfiltered and clean-eligible results.
Use the same two prefixes as in the stopping and sparse-mask studies.

## Hypotheses and procedure

Compute the 64-dimensional mean right digit values in the original prefix
from the development left inputs as in the other studies. Let delta be
mean(d) minus mean(b) in the KV group shared by H7 and H8. Change each
head's contribution from R by its own original attention weight times
P delta (high), or (I-P) delta (low) before the output projection. Thus
the changes are orthogonal and sum to the mean-code difference within
each head at the same query. They need not sum after nonlinear responses.
Nothing else is restored. The primary test uses a separate orthogonal
projector for each of H7 and H8, held fixed across all three digit
queries, rank eight in the full value space. Also test a common and two
independent rank-four projections restricted to the eight-dimensional
span of the centered means. Finally allow a separate rank-eight subspace
for each head and query. No change at the newline query.

Use seeds 760, 761, 762. Initialize at a random subspace, orthogonalize
via Cholesky and train only that basis. Fit with the mean of three
digit cross-entropies for each complete hybrid under teacher forcing,
including all development comparisons. Use 256 Adam updates with 48
directed comparisons per step, both predictions, initial learning rate
0.02 reduced fivefold after 192 updates. Fit the original and shifted
decompositions starting with identical subspaces and paired examples.
Check the suffix calculation against the native model on forced histories.
Use the original model in greedy mode to evaluate both projections, their
random initializations, a full change, the corresponding head and time
controls and no changes. Use no target tokens or target activations for
the projection at evaluation. Keep all three seeds and both prompts.
Evaluate each learned decomposition against both rules. The main score
requires *both* complete integers and newlines on a comparison. Also count
cases where both directions of a pair succeed. Repetition of the same
multiplicands and factors limits statistical generalization.

The intervention supplies a new code at the input to the calculation.
Success would show the existence of a controllable split under this
parameterization. Even a strong result could be a new computation enabled
by the learned directions. Failure leaves open other split rules and
internal partial products elsewhere in the model.

## Disentangling the effect of time from the effect of directions

The time-specific projectors improve over the two head-specific ones
on the original test prefix. They also send a smaller fraction of
the change to the high term at later queries. Can a simple change
of strength with time explain that pattern? Reuse the same panels and
both rules, so this is exploratory. Compare the timed projector with

* six learned fractions between 0 and 1, one for each head and time,
  initialized at 0.5. Fit the six logits at the same learning rate,
  number of steps and minibatches as before, with the same three seeds
  for sample order. The two coefficients sum to one. Such a split is
  generally not orthogonal.
* six independently trained rank-four projectors confined to the rank
  eight span (same initialization as the narrow test for the first
  time, same sampling).
* the component of the existing timed high change inside the rank-eight
  digit span, its projection on the original difference, its projection
  perpendicular to that difference inside the span plus the average
  high fraction for the matching head and query, and the in-span change
  with the perpendicular-to-span component negated. In each case assign
  the remaining difference to the low edit. The average fraction uses all
  72 ordered digit differences, weighting by their squared norms. Test
  that same average fraction on its own. None of these diagnostic
  manipulations is required to preserve orthogonality.

Evaluate raw and eligible, both correct, each correct, and reciprocal
counts. Compare against the full timed condition for both offsets.
Include all seeds and both prefixes, including comparisons with
the time-only assignment in rule5. Do not use any target activations,
histories or hybrid labels to choose an intervention at test time.
