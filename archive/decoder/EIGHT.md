# What can each subset of the eight reads do?

The input search in [CUTSET.md](CUTSET.md) and the separate
stability check recovered the same eight reads in block 16.
We know the local error reductions and the results of earlier
experiments with related inputs. We specified this comparison
while the 539-question CPU generations were still running,
before examining their accuracy. The search is exploratory.

## Primary comparisons

Keep the sources and means in the input search. Use the frozen
choice of eight first obtained on the 261 development equations
without arithmetic labels. Enumerate every subset, even those
with no access to the right input. Generate four tokens with a
fresh forward pass for every choice. Test the original development
set and both layouts of the same test equations. The development
questions contribute to the multiplier bank, the test questions
do not.

1. For each size, what is the range of exact answers including
   the first newline? Which subset maximizes successes on
   development, breaking ties by smaller binary index? Keep
   that selection for both test layouts. Compare with selecting
   by local error among subsets of the eight. Any best possible
   test count is a descriptive bound only.
2. Which reads are consistently helpful? Report each deletion
   from eight, each addition by itself and the signed average
   contribution to exact answers over all switching orders.
   Cross the right entries of H7 and H8 at a fixed set of
   other reads. Among the 64 contexts, report the range of
   their difference in differences. Show the four outcomes
   with all six left reads available and with the three left
   reads of the four-read solution.
3. For each of the 24 blocks independently, optimize the local
   criterion with exactly four or eight reads allowed only in
   that block. Also optimize over all blocks except 16 and
   separately without each or both of the two right reads at
   16. We can then check whether similar budgets elsewhere
   give similar behavior. The local criterion may miss a
   causally better set of reads.

## Implementation

Use the same NumPy prefixes and masks. Reimplement free
generation in float32 with PyTorch and the original, hash-checked
weights. Use every attention probability, all MLPs and the
full output vocabulary. Compare four-token argmax sequences
on the overlapping plans to the independent NumPy calculation.
Preserve a single set of sources when comparing plans within
a layout. Resample the 60 test left operands in pairs for
intervals on the main H7 and H8 effects. The masks only
restrict access to the four positions containing the question.
They do not isolate the complete computation within the network.
