# Does the residual skip carry an earlier copy of the multiplier?

## Motivation

In [ACCESS.md](ACCESS.md) the original demonstration set gives 262
of 539 joint successes with block 16 alone and 444 when the earlier
reads can also affect the skip. This does not identify whether the
skip brings useful information about the requested multiplier or
whether it suffices to neutralize the fixed background digit. This
follow-up is designed after seeing that comparison and before
running the conflict tests. It reuses the same grid.

## Predictions and comparisons

Use ordinary token entry in both backgrounds and both sets of
demonstrations. As in the Skip condition above, both changed inputs
are supplied at block 16. Keep the query and answer memory of 16
at the fixed question. Supply the early left input to the skip,
allowing every block below 16 to see it. Keep the sign and all
later prefix entries fixed. Generate freely from the equals sign.
For each requested n and b change the multiplier of the earlier
computation to each of 1 through 9. The multiplier available at the
operand position at block 16 remains b. The later blocks see only
the constant prefix and the changed answer positions.

Test for a target advantage of matching the earlier multiplier, over
the mean performance of the other eight digits. Check how often a
mismatch yields the exact product predicted by the earlier digit.
Distinguish this from producing the target and from producing a
different product of the left number. Compare with averaging the
nine earlier residuals at each actual generated token. Use both
the full mean and a leave-target-out mean. All candidates for the
mean have the same requested n and the same token history. Test
another intervention that holds the early right input fixed to the
background while exposing the requested left input through the skip.
This is an independent implementation of one of the 64 arms.

## The signal at each position

Also supply the requested multiplier through the skip at any subset
of the first three queries and its mean over the nine alternatives
elsewhere. Use the mean at the newline query in those eight arms.
Separately allow the changed right input before 16 only in one
selected earlier block, or in all except that block, for every
block 0 through 15. Keep the left available throughout. Measure
the contribution of blocks 10 and 14 together, chosen from
[PARTITION.md](PARTITION.md). These comparisons limit access to
the right cache entry. Positionwise variation is in the state of
the skip and runs on each intervention's own history.

Report unfiltered exact numbers and newlines. Give counts by
background, under both and by multiplier. Compare the two path
controls with saved predictions through all four steps. Keep
mistakes and report the digits of each wrong numerical output.
Positive effects of the requested early digit could reflect
compatibility with block 16. They do not imply that the skip can
produce the target on its own.
