# Can one factorization predict the contribution from another?

We know that the state after block 16 can sometimes transfer a
partial-product prediction and that M20 combines the two operands.
Earlier tests of the numerical form used polynomial fits and required
extrapolation to unobserved products. Here we test a different
implication of the arithmetic interpretation. We fixed this analysis
after counting which pairs are identifiable, before measuring this
intervention. The questions themselves have been used before.

## Prediction and identifiability

For every question (10a + u) × b, at the equals sign measure a
particular vector F(a,u,b). It can be the output of one MLP or
the full state after a block. No answer token has yet entered the
state. The hypothesis allows an arbitrary function of the tens
partial product, an arbitrary function of the full left operand
and an arbitrary function of units and multiplier.

    F(a,u,b) = L(a,u) + R(u,b) + P(a b) + error.

We put no metric or smoothness on the products. For each unordered
pair of high digits a and b, remove *both* orders at *all* values
of u. Estimate the right hand side at those cells from the other
cells alone by unweighted least squares. Include a pair only when
every prediction is identifiable without a choice of coefficients.
This requires the held-out design rows to be in the span of the
training rows. Equivalently deleting them must not decrease the
rank. Check the ranks before every experiment.

There are 18 identifiable unordered pairs (32 ordered, 320 questions).
For example predict 23 × 6 from a fit excluding 2,6 and 6,2 for
all ten units, using 3,4 and 4,3 as the other pairs with product
12. Terms such as log(a b) can also be expressed by the two
additive functions. We make no claim that P is uniquely determined.
The predicted vector at a held-out cell can still be unique.

Compute in the space of functions on questions, not channels.
The residual degrees of freedom of the product term are the
rank of its one-hot design double-centered across a and b.
Fit the average over u first and let the remaining across-u
deviations have their own additive fit. This gives the same
prediction as using the full design. Check equivalence numerically,
including zero weight on every excluded equation.

## Controls

* Drop P. Keep L and R fully flexible. This additive model allows
  all u,b interactions including carry and units information.
* Scramble the labels 1 through 9 by the same permutation on the
  two high inputs. Fix the two held-out digits. Require that
  *none* of the true alternative pairs for the requested product
  retains that role. This is a relabeling of training cells only.
  It preserves the design spectrum, coefficient lengths, number
  of witnesses and zero weights for the excluded equations.
  Use 32 permutations per held-out pair. Seed 82119. As controls
  for geometry, report the mean and range, not an independence
  test across equations.
* With the very same training cells, allow a symmetric
  relation through the best additive fit plus functions of a+b
  when estimable. Report coverage separately. As a stronger
  non-product comparison use the 16 interactions of powers 1 to
  4 of a and b. Check the rank condition for every comparison.
  Where sums fail to be identifiable omit them only from this
  separate comparison.
* For a fixed ordered pair, contrast fitting on the full set
  of units with fitting the high interaction from the other
  nine units only. Keep the additive terms for the current unit.
  These fits must still omit the two held-out orders throughout.

## Readouts and causal interventions

Use the float32 implementation of Qwen2.5-0.5B. Compute the
prediction error relative to the additive fit at every block.
Report both individual MLP writes and the entire residual after
the block, with per-pair results for M20. For an exact
positive control, repeat the reconstruction on a synthetic
vector that satisfies the hypothesis. Check that the scrambled
predictions differ. This control is for the analysis, not
evidence of the network's strategy.

Use the original question's actual residual skip and all other
computations. At E replace only M20's write by its prediction,
or separately replace the state just after block 20. Apply
the same comparison in M16 through M23 and the corresponding
states. The primary comparison is M20's write. With each
replacement ask for the full-vocabulary leading prediction
and generate freely through the newline. The effect of later
reads, which can still see the actual equation, is deliberately
preserved. Run both demonstration sets. Report all 320 questions
and original successes, plus the number of output strings equal
to the original through the newline. Group uncertainty by
unordered pair. Also give counts on three-digit products.
Do not use a desired digit, generated answer or product label
to tune any coefficient. Identify demonstration facts
where relevant. This design tests whether a specific predictor
can replace part of the model, not whether it implements the
predictor or necessarily uses the intermediate variable.
