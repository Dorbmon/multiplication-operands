# Does the multiplier read generalize to another notation?

An equal-output swap distinguishes the digit in the question from the
complete answer. A value at R might nevertheless be useful only for one
token. We add this test after seeing the cross-operation, order and
change-of-notation results for arithmetic signs. The six symbol sets
were chosen after checking tokenization. We have not used their model
outputs for selection.

## Panel and endpoint

Use Qwen2.5-0.5B block 16 heads 7 and 8 and Qwen3.5-0.8B block 15 heads
0 and 3 from the previous scan. Take all 60 left numbers with test tens
in ascending order. Assign the starting multiplier cyclically from
3,4,5,6,7,8,9,1,2. Each left operand is paired with all nine intended
digits except for the demonstration 67 times 5. Exclude no model
errors. Score exact free products with newline on 539 equations and
give the primary result for the 479 changed multipliers. Use all nine
outputs per left operand whenever testing label permutations on the
complete 59 left operands. Report a clean-endpoint sensitivity check.

For target digit d the only intervention is on the designated heads'
read from R at E and each subsequent answer query. Keep the original
query, keys, other heads and the R query. For all unedited components
restore outputs using a copy on the same generated history. Include a
zero-change copy and a same-batch unmodified control as software checks.
Also report raw use of the stronger head alone and the standard bank
from development left operands. Score new demonstrations or other
direct arithmetic in their own right only as comparisons of input
competence. They do not supply the intervention.

## Two sources for each symbol

Use digits 1 to 9, their full-width forms, the common Chinese numerals,
the financial Chinese numerals, the English words in lower case, and
the letters A through I in order as a non-numeric comparison. Try
the last token of an incomplete multiplication prefix ending in 24
times the requested symbol, and the same token after a line containing
only the English word Item. Both stop before any answer. Use the
multiplication sign in these sources and in the separate question
testing whether the unedited model can use the notation. This avoids
token merges, for example those found for some English words directly
after an asterisk. Require the prefix, the single symbol and the equals
sign to tokenize separately. No new parsing of outputs into the source
alphabet is allowed. Score conventional digit outputs only.

## Code changes without matching any translated pair

Let B be nine native mean values, one per Arabic digit, averaged on
the 29 development left operands excluding 23. Let W be the matrix
of nine values in one source context and script. Retain only the
key–value groups used by the receiving heads. Compare the following
banks. The same operation acts on every row.

* Raw W.
* Shift to the mean of B without changing relative coordinates.
* Project the centered W onto the span of centered B and scale the
  whole projected bank to the centered B norm. Add the mean of B.
* Apply that same construction to the orthogonal remainder.

None of these operations uses a correspondence between a source
symbol and a target digit. As an additional diagnostic compute the
unscaled fraction of centered energy in the span, the closest centered
native vector by cosine for every symbol and the numerical rank of
each matching cosine. Preserve singular values and all bank coordinates.

The projected result is an intervention informed by the native digit
space. It need not equal spontaneous cross-notation use. Tests are
exploratory. For each bank separately compare the matched labels
to all 9! relabelings of the source alphabet, with a single permutation
shared across all complete left-operand groups. Count how often they
equal or exceed the matched total. Also compare hits to the unchanged
output and to source-format arithmetic. Reusing a small set of symbols
does not yield hundreds of independent tests of notation.
