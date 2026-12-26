# When a disabled read still carries a real equation

In [the input experiment](CUTSET.md) and [the eight-read
experiment](EIGHT.md) an unavailable input is replaced by the
mean key and value over the 261 development questions. We have
seen the resulting test accuracies and the earlier conflict
experiments. A mean key can change the attention weight, and
the response to the mean need not be the mean response. We
specify the following comparison before running it. It is an
exploratory check on the same grid.

## Intervention

Use every one of those 261 questions as the background in turn.
Give every unavailable read the actual key and value at that
position in that question, always with the current demonstrations.
Use the same background at all disabled positions and blocks,
including the operator and the multiplier. This preserves the
dependence between unavailable entries across positions and layers.
Each available read still receives the original independent source
in the input experiment. The right source remains the mean for
that one multiplier, even in this test.

Generate freely in float32 over the full vocabulary at all four
queries for each of 539 test questions with both sets of examples.
The test and background sets have disjoint left operands. The
background can still have the requested multiplier, left units,
answer or a demonstration fact. Keep every combination.

## Comparisons

1. Use just block 16, every block except 16, or all reads except
   H7 and H8 at the right input in block 16. Check all available
   and none available as endpoints.
2. Take the existing four and eight reads and the fixed solutions
   for 90%, 95% and 99% of the local error. Add the earlier right
   reads H4 in block 10 and H13 in block 14 to the eight, and to
   all of block 16, in separate runs. For the eight also allow
   every earlier head at the right input as a comparison.
3. With all available except H7 alone or H8 alone, measure the
   losses when a real competing input replaces the missing right
   read. Allow a real competing right operand at both reads too.

Reproduce the mean condition in the same implementation. Check
the four tokens against the previous NumPy runs for every shared
condition. Check the arithmetic mean of actual replacement states
against the original replacement and keep minimum top-two margins.
Compare a small sample of non-mean calculations against NumPy.

## Measures

Score through the first required newline, including every digit.
Compare accuracy with the mean replacement to the uniform average,
the range across individual questions, and the number that are
correct in **all** 261 backgrounds. Count constant answers including
errors and give the worst and best cases. For primary comparisons
resample the test left operands, retaining their complete vectors of
background outcomes. These are finite-grid sensitivity analyses.

Tabulate separately accidental agreement with either requested
digit and background multipliers of one. Where the four products
are distinct, compare the true answer, both hybrids and the
background product. Require an additional breakdown with both
left digits different. Do not count repeated backgrounds as new
arithmetic facts or treat robustness to these settings as proof
that a complete circuit has been isolated.
