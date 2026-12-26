# Can one Qwen3.5 checkpoint read the other's values?

## Motivation and timing

In the common 54-direction development scan, the 4B and 9B-Base
checkpoints both select block 19, heads 15 and 11 in that order, and
the response in M23. Both have four key/value groups with 256
coordinates each, despite different residual widths. The 4B results
suggest an extra read at block 23. The numbering alone does not tell
us if one model can use the other's values unchanged. Both development
scans and the primary 200 conditional test directions are already
available. This is a follow-up using those same equations, specified
before extracting any of the cross-checkpoint values. No conclusion
about how a checkpoint was trained follows from numerical alignment.

## Unfitted transfer

Use the original two demonstrations. In each model end the input at
the multiplier, with no equals sign or subsequent tokens. At 19 and
23 take the mean value for each digit 1 through 9 over the same 29
development operands as in the original digit table trial. Use all
200 test directions in both transfer directions. Never take a value
from the target product. The recipient remains the only model that
runs on the test question during an edit.

On the unedited recipient trajectory for the desired answer, swap in
the donor checkpoint's mean for the desired multiplier, without any
translation, optimization, centering or scale correction. Primary edit
sets the value in all heads of block 19 for every query from equals
onward. Also try just the two selected heads (15 and 11), their
complement, and both blocks 19 and 23 in all heads. Keep the actual
recipient queries, keys and output projection. Reset the residual at R
to its ordinary counterpart after each edit. Score exact continuation
through newline via causal target-prefix scoring. Include native
digit means and the actual recipient-checkpoint value from the target
multiplication in separate controls. Include the base and target
equations with their own continuations, identical replays and an edit
which changes only queries after the first.

## What might align?

Use the raw donor vectors as above and also compare the following
operations. Work independently in each key/value group and layer.

* Subtract the mean over the nine donor digits and match the total
  centered length to that of the nine local digit means. Restore the
  local mean. No digit pairs enter this calculation. As a negative
  control use a cyclic shift of one in the donor labels. A second
  control permutes the coordinates in each group (three fixed seeds).
  Also exchange the two selected groups 2 and 3 within the source.
* Project the centered donor variation into the span of the nine
  centered local means, or onto its orthogonal complement. In each
  case match total centered length and add the local mean. These are
  informed interventions. The digit span itself contains arithmetic
  information.
* Estimate a separate orthogonal transformation from the values for
  alphabetic tokens, without any digit tokens or arithmetic prompts.
  Choose 1,280 shared lowercase tokens of three to ten letters, by
  seeded sampling from identical token IDs. Exclude English number
  names. Present each after the label “Item” and a newline. Fit on
  the first 1,024, check alignment on the last 256. Subtract each
  model's token mean before fitting. Apply the rotation to the
  centered digit table and match length and mean as before. Fit a
  second rotation after shuffling the alphabetic correspondences.
* For comparison fit a rotation using the nine digit labels themselves
  and score on the 200 requests. The mapping sees every digit label.
  It serves as a positive control for the procedure and cannot provide
  independent evidence of common coding.

Use no change to the recipient's final vocabulary, no search over
layers, heads or transformations, and no fit to test outputs. Report
all requests and both-endpoint eligibility, and pair differences by
left operand. Report centered cosine scores before and after
alignment, retrieval of the same digit by cosine similarity, and the
rank of the correct correspondence among all 9! assignments under
total centered cosine. Ranks describe these fixed labels. They do not
constitute an independent significance test across checkpoints.
