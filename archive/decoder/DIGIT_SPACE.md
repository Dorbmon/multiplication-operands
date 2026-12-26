# What part of the change at M20 carries the effect of H7 and H8?

We saw that high-product fits at M20 give more correct answers
than additive fits, that similar gains arise for first-digit
codes, and that keeping only the part aligned with the first
digit among the training equations does very well. Those results
concern combinations across examples. We now test projections
in the 896-dimensional space of actual M20 writes.

We have checked the ranks of the training labels. The questions,
usual two-head edits and several other analyses of this grid
are known. These conditions are fixed before measuring their
effect on the two-head edit.

## A single fit

Use the 261 development equations and original demonstrations
only. Neither the 539 test questions nor the second layout
enters training. Regress the M20 write at the equals sign on
arbitrary indicators of the entire left input and of the pair
(units,multiplier). Residualize the indicators of the leading
digit of the correct answer on the same variables. Project
the residual of M20 onto those residualized indicators.
Use the right singular vectors of the resulting fitted response
as an orthonormal basis for the activation space. The rank
is at most eight. Test all nested ranks from one to eight.

For comparisons use the first eight singular directions of
the response fitted to the high product ab, to the tens digit of
the answer and to each of five permutations of first-digit labels
across equations. Compare also with the first eight directions
of the residual response without reference to any answer, and
of the raw centered writes. Register the permutation seeds
701 through 705. No choice of directions is made on test answers.

## Two paths through M20

Take the original and new substitution tests in COMMON.md.
Generate freely in float32 over the entire vocabulary.
For each change of the right value in heads 7 and 8 let f and
g be the original and changed M20 writes at the equals sign.
For a projector P put v=P(g−f), w=(I−P)(g−f).

* In the edited trajectory use f + v or f + w as M20's write.
  The skip, other components and later reads including their
  multiplier change remain on the edited trajectory. Include
  f and g as reference points. Also test v and w scaled to
  the full length of the change.
* In the ordinary trajectory use f + v or f + w as M20's write.
  The skip, other components and later reads are ordinary.
  Include f and g and the same matched-length versions.

Change just the one write at the first query. All subsequent
states evolve with their own generated tokens. Verify the two
unchanged endpoints against COMMON.md. Report full answers and
leading digits on all questions and the cases with both ordinary
endpoints correct, with a separate count for changed leading
digits. Compare gains and losses resampling whole left numbers.
The primary comparison keeps the leading eight directions or
their complement, with no length change in the edited trajectory.
Measure the fraction of the squared change projected in each case.

## Without a multiplier change

Take the minimum-norm nine class coefficients of the fitted
response above. For each of 539 ordinary questions add the
difference of two such vectors to the real M20 write at E.
Subtract the coefficient for the actual first digit predicted
by the unedited model. Add the one for each digit 1 through 9,
also at half strength, double strength and with reversed sign.
Keep the input and every later computation intact. Check the
no-change case. This supplies a digit to the intervention.
It asks whether the direction has the predicted effect.

Score the requested first token and separately a full change of
that token preserving the original suffix through the newline.
Count outputs equal to any true product of the same left operand
with a multiplier 1 through 9. Include the subset where the new
digit cannot start any of those products. Require the ordinary
answer to be correct for a separate comparison. Rank or scale
selection on these results would need a new test.
