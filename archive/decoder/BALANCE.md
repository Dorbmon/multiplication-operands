# Does the prediction need anything beyond the final answer?

The original and new results in FACTORIZATIONS.md were available,
as were the counts on synthetic codes depending only on the answer.
We checked the rank and availability of predictions with nuisance
terms. We did not inspect the WITNESSES.md scores or evaluate
this separation before choosing the tests below.

## Separate a correction in the space of training examples

Let A be the additive prediction and let D be the correction that
takes it to the product prediction. Both are weighted sums of
observations on training equations. Write d for the coefficient
vector of D. It is the same across all ten units digits. For
the same 18 exclusions as before, form the following design X
on **training rows only**.

* Allow arbitrary effects of the left input and of the pair
  (units, multiplier). This is the additive model.
* Add an arbitrary effect of the correct answer on that training
  equation. This includes every feature that is a function solely
  of its answer, linear or nonlinear.

Project d onto the column space of X to get h. Write r = d − h.
The r correction sums to zero over all training rows giving each
answer. It also sums to zero for each left input and for each
pair (units, multiplier). The same holds for the latter two in h.
This split is fixed by the training questions. It uses neither
the desired answer on a test question nor the model's predictions.
It is a projection of *coefficients*, not activation space.

For a training table made up entirely of additive features and
any encoding of the answer, r has exactly zero effect. A nonzero
effect does not uniquely identify the partial product. It can
reflect other interactions that distinguish different equations
with the same answer. The other component h can also transmit
information about the partial product because of its correlation
with the answer.

## Checks and interventions

Check exact exclusions, orthogonality and annihilation on a matrix
containing every indicator. Confirm agreement of the predictions
from two independent coefficient calculations. Repeat using only
the first digit as the additional nuisance label, then using the
answer with its units digit removed. For a specificity comparison
use a function of the left tens plus the multiplier in place of
the answer. Its number of categories differs. No assertion of
exchangeability is appropriate.

Use A, A + D and each part of D separately. Test each part with
both signs and with its original length or the activation length
of the full correction for the same held-out pair. Also remove
each part in turn from the actual vector on the original trajectory.
The matched lengths use training equations only. Report coefficient
and vector norms. Primary comparison is complete free answers
with A plus the unscaled r or h correction for M20. Include S20,
both prefixes, leading tokens, ordinary and altered complete
answers, and paired gains and losses with resampling by unordered
recipient pair. Also compare the errors against the true vector
across layers before and after the split.
