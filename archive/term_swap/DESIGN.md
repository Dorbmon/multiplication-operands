# Opposite interventions with the entire answer held fixed

## Why this comparison

The earlier two-projection test trained and evaluated on equations
whose four combinations had different middle digits. Transfers could
therefore be confounded with changing the answer toward the donor.
Two equations can agree on all answer tokens even when the contribution
of the high multiplication and the low carry to that answer differs.
15*8 and 24*5 both give 120. Their tens products are 8 and 10 and
their low carries 4 and 2. In the first equation substituting only
the high term should give 140, only the carry 100, both 120 again.
Neither different answer is present in the prompt. Agreement on
the hundreds digit permits a change only at the next query.

## Data and folds

Use the 613 three-digit products and exclusions from the earlier
experiment. Demand different left tens, units and multiplier, plus a
shared hundreds digit for all four recombinations. In the main new
test there are 204 directed comparisons with identical complete
products and distinct predictions for the single changes. The broader
test adds 1484 with only the first two digits equal. The ordinary
four-way contrast requires four different tens predictions.

Assign each two-digit answer prefix to a single fold. Within each
hundreds digit, sort prefixes by decreasing frequency then by prefix,
randomly assign each successive group of three to the three folds,
and use a shuffled subset for a partial group. Seed 40625. This avoids
the severe imbalance of an unstratified split. All facts that share
an answer, even through its first two digits, are held out together.
Fit only with ordinary four-way contrasts outside the test fold and
score pairs entirely within the fold. No equal-answer or shared-tens
pair is used to fit, rank or stop. This is a follow-up on the same
arithmetic domain, not a new dataset unseen during study design.

## Intervention

Retain the two disjoint rank-eight subspaces, Cholesky parameterization,
seed 760, learning rate and 192 steps from decomposition/exchange.py.
Use batches of 64 in both networks. Fit on clean-correct endpoints.
Evaluate by full-vocabulary argmax. Primary sites are the input to
block 19 in Qwen2.5-0.5B from the earlier experiment and the input to
block 17 in Qwen3.5-0.8B from its local interaction peak. As a secondary
analysis search every site from the main value read through the final
unnormalized residual and choose by the sum of both individual
training counts, then earlier site. Show every test curve as exploratory.
Compare untrained orthonormal directions, the entire residual, and a
trained decomposition using (a-1)b and K+b instead. Separately score
trials where these two additional predictions also differ and where
both still have the same hundreds digit.

Require the two intended changes, the unchanged joint prediction,
and agreement in the reverse direction. Report the components as
well. Score the number including the unchanged final digit and newline
in independent greedy runs for the equal-product panel. A result at
the tens digit cannot by itself establish the numerical representation
of ab, let alone a unique multiplication algorithm. A failure to
transfer is conditional on the subspaces, position, training scheme
and downstream context.

## Decodability

For a descriptive comparison with intervention, ask whether activations
can reveal the higher carry in an equal-answer pair. Use least squares
with fixed ridge penalty on centered residuals, predicting the scalar
low carry. Compare with raw digit indicators and the available answer
prefix alone. Report paired ordering accuracy with ties worth half.
An activation could encode several correlated variables. Decoding a
contrast does not establish its use by the remaining network.

## Matched training contrasts

The ordinary training panel lets a shifted counterfactual change the
hundreds digit while its prompt keeps the old hundreds token. This
could unfairly disadvantage that decomposition even on a fairer test
panel. Repeat both fits at the two primary sites on the subset where
all six tens predictions differ and the hundreds digit never changes
for either decomposition. This reduces the available training pairs
to 1,524, 1,634, and 1,770 before filtering. Each fit uses the same
training cases and minibatch indices as its competitor, with three
random initializations (760, 761, 762). Score both predictions and
the simultaneous swap against each method's own answers. Also score
each basis against the other method's answers where they are disjoint.
The transfer of a held-out prefix is the issue. The three seeds test
optimization sensitivity, not independent replications of the test data.

## Can the probe beat an additive explanation?

On the Qwen2.5 equal-product contrasts the ordering score at block 19
was 194/194. An additive predictor from indicators of the three input
digits already scored 186/194. Check the magnitude of the carry change
and how much residual error the states remove beyond these indicators.
Center train rows separately within each two-digit answer prefix.
Regress the carry and every feature on the three digit indicators
using least squares in the training set. A nuisance-only model uses this
estimate of the carry. A partial ridge predictor adds a prediction
from just the residual state, with penalty 0.01 times the average
diagonal of its row Gram matrix. Estimate coefficients without the
test fold, then evaluate differences on test pairs. No access to a
test-fold mean is needed. A difference rounded to the nearest integer
must match exactly. Report squared error relative to predicting zero.

In a separate test for generalization, hold out the ordered high
input pair (a,b) and the low input pair (u,b) simultaneously. Index
each by the sum modulo three. For each of nine fold combinations use
every fact matching both indices for evaluation and require that
neither index matches in training. Compare plain least squares on
the three input digits and the hundreds digit with partial ridge on
each residual. Report both carry and high-term predictions in the
original fact domain. This split can repeat answers between fitting
and evaluation and it need not hide an input pair when it occurs in
the opposite role. Repeat with the two later answer digits added
to the nuisance model, as a diagnostic unavailable to the inference
procedure. In that test the carry and high-term residuals necessarily
sum to zero, so improvements cannot distinguish the two terms.
