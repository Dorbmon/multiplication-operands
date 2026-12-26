# Does matching the partial product matter for the answer?

On the original prefix, the held-out product fit in FACTORIZATIONS.md
gave 234 complete answers for M20, against 143 for the additive model,
despite worse error on the vectors. Withholding the current units
when fitting the interaction gave 233. The synthetic positive
control and the small independent implementation passed their
checks. We designed this follow-up after those observations and an
inspection of the coefficient sizes and available donor pairs,
before examining results on the second layout.

## One other factorization

Use the same 320 equations. Let i be the unordered pair of the
left tens and multiplier, p their product. Among the 44 other
unordered pairs of digits 1 through 9 there is exactly one other
pair w with product p. Call an arbitrary other pair j and its
product q. Use all 44, including w.

Fix one activation F at the equals sign. Fit A to each units
slice on all cells excluding i in both orders. It allows arbitrary
additive row and column effects on that slice. Let V_j be the
average F across both orders of j (one for a square) and all nine
other units digits. Let Z_j average F minus its corresponding
additive fit over those same cells. Write P for the product fit
in FACTORIZATIONS.md using the other nine units, and F for the
recipient's actual measured vector. Test five changes.
The quantities without a subscript use the requested input.

* Single uses A + Z_j. This needs one other pair for the correction
  and uses no interaction labels in the fit for A.
* Fit uses P + Z_j − Z_w. This keeps all other contributions to
  the product estimate fixed.
* Actual uses F + Z_j − Z_w. This tests whether the same difference
  works on the real trajectory.
* Raw uses F + V_j − V_w, omitting the additive correction.
* Self uses F + V_j − V_i. This comparison does see both orientations
  of the recipient across other units digits. It does not require w.

When j equals w the Fit intervention must reproduce the other-nine
prediction. Actual and Raw must reproduce the original. Single
and Fit are reconstructions that exclude both recipient orders.
Actual, Raw and Self start with the original vector. Swapping
these differences is an operational choice. The data do not
identify P(q) minus P(p) independently of the row and column
terms, since an arbitrary sum of log factors can be moved between
them. No claim about a unique product variable follows.

## Controls for what the same-product correction preserves

Use both M20's own write with the residual skip intact and the
full residual after block 20. Use both prefixes, full vocabulary
and ordinary generation. Keep all later reads in the network.
Compare the original answer under the correct pair and under
the numerically nearest other product. On a tie choose the smaller
q and then lexicographic order of j. Separately restrict to an
alternative with the same multiplicity (square or distinct digits)
as w and no digit in common with i. For the first comparison also
score the subset where the original and altered high terms predict
the same first digit, same length and different tens. No correct
answer is supplied to the model. The restriction uses the arithmetic
predictions only at scoring time.

## Can we actually change the high term?

On every j other than w compare exact answers to the original
and to 10q + ub. To separate the latter from copying, restrict
to disjoint digits, nonzero units, and three-digit original and
target. Require all 10q + ub, the original and the replacements
10q + uc and 10q + ud (one if c=d) to be distinct, where c,d are
the digits of j. Also report results when target and original
have the same hundreds. Finally, whenever two different donor
pairs can supply the same non-original q, score both together,
separately on all requests and this stricter subset. Count
correct high changes, returns to baseline and desired first
digits. Report paired differences and resample entire unordered
recipient pairs. These counterfactuals share most of their inputs.
