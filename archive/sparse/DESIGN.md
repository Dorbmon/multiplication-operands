# Can a fixed set of channels carry complete substitutions?

This is an exploratory follow-up to the Qwen2.5 localization at the equals
sign and to the conditioned tens-digit analysis. The two changed reads
are H7,H8 at block 16 from R, and H0,H4,H6 in block 22 from E. The latter
can read a changed key and value at the first query after E only. All
other attention outputs after block 16 follow an unchanged branch on the
history being generated. Retain only a selected subset of the scalar
activations just before the MLP down projection. Apply the same subset at
every query, always using the ordinary reference for unselected channels.

Use all 1,370 development comparisons with both products in three digits.
Under teacher forcing on the desired answer, run the recipient once to
measure the residuals, the multiplier reads and the later attention to E.
Apply the changes analytically using float32 on the measured weights. Define
the objective as the sum across the three digits of the desired digit
logit minus the mean digit logit. Each scalar is assigned one mask shared
across all positions. Integrate the gradients of this objective as all masks
vary jointly from zero to one, using Gauss-Legendre quadrature. The changed
attention reads remain available. These derivatives are used only to choose
channels. No weights are updated. Check completeness and compare against the
activation norm criterion. This step uses development labels.

On the same development cases use a free synchronized replay of the original
network for selection. For each per-layer width in 8,16,32,...,4096,4864
keep the top channels ranked by RMS attribution across comparisons. Also rank
globally for the same total count. Choose the smallest count retaining at
least 90% of correct free substitutions by the dense restricted network on
clean-correct endpoints, breaking ties by total hits and then in favor of
the per-layer selection. Keep this fixed. Test the complement, five random
sets with matched counts per layer, a matched norm ranking, omission of
individual modules and changing only the gate or up input in M20.

Use the 2,510 three-digit comparisons on the other left tens, the other
1,794 comparisons on those same tens, and an additional prompt with no
test demonstrations (58*9=522, 26*3=78). When lengths change keep timing
fixed. The changed E read always occurs at the first generated query.
Retain all rows, including ineligible answers. No target tokens are forced
in the reported transfer tests. All answers require an immediate newline.
The design was fixed after the other circuit experiments, which included
these same problems. It measures a restricted response to one manipulation
and cannot establish a complete account of multiplication.

## Fitting a set of channels jointly

This follow-up is motivated by the large budget (32,768 out of 38,912)
selected by the attribution method on development inputs. It is separate
from the original analysis. Preserve all original scores. The same
problems and prefixes are used here.

Choose binary subsets of 512, 1024, 2048, 4096, 8192 and 16384 channels
across the eight layers. At each budget, compare the global ranking and
a fitted subset starting from that ranking. Optimize a real score per
coordinate by Adam, using the hard top-k operator in the forward pass and
its straight-through gradient estimate in the backward pass. No gains,
biases or model weights are learned. The score uses an initial positive
offset for coordinates with high integrated gradients. Minimize the
mean squared difference from the full restricted model's centered ten
digit logits at the three queries, on recipients with the desired digit
history. The model's own response supplies the targets, including cases
where it is wrong. Use all development rows for 400 updates at each budget
in shuffled batches of 64 with each of two seeds. Record all masks and
the optimization trace. Evaluate all final masks on development by actual
free generation. Prefer the smallest budget with at least 90% retention
on both seeds. If none reaches it, use the largest. Re-evaluate all
budgets of both seeds on all test examples. For both seeds at the selected
budget evaluate their complements and their stability under channel
omissions. Also test mixing subsets learned separately. Overlap alone
does not measure function. A mask fitted to a task may enable a different
solution from the one used by the full computation.

Our global attribution ranking uses development labels. Function matching
also sees the desired histories. No test cases enter subset construction.
These are further tests of the same finite problem, without a separate
unseen task or model.

## Checking the straight-through estimator

The first two budgets increased the error as training progressed.
This motivates a separate discrete search initialized at the same rankings.
Check the gradient of the underlying continuous problem by finite
differences. Compare error along the straight-through trajectory and
keep those results, even if all other changes work better.

Use sets of 256 distinct development contrasts chosen separately for each
seed, with no test data. The ranking for initialization still uses the
entire development set. For a proposed change of one mask entry, approximate
the change in mean squared error by its signed derivative plus the mean
squared norm of that channel's logit derivative. Estimate the latter by
back-propagating independently sampled random signs for every digit and
summing squared derivatives over examples before averaging. Rank insertions
and deletions by these costs, trading the best pairs up to a quarter of
the budget, provided the two costs sum to less than zero. Try reductions
of this number by factors of four down to one. Check the actual error
of the 256 examples and accept only a decrease. Repeat 24 times. Repeat
all six budgets with both seeds. Score full greedy behavior as before.
For the chosen size include controls for layer, mask intersection, one-sided
differences, and switching from one seed to the other after each layer.
This is an empirical approximation, with no guarantee of near-minimality.
