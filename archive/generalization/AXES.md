# Is the agreement specific to learned arithmetic features?

The cross-checkpoint digit values are similar, and in one key/value
group the raw alphabetic values at identical token IDs match in every
one of 256 cases. These observations led to a check of how much the
checkpoints agree even at the level of their parameters. The token IDs,
projection names and tensor sizes are known. The measurements below
were chosen before comparing individual weights.

Treat one column of the input embedding matrix as a vector over the
first 1,024 alphabetic token IDs used for BRIDGE. Center each vector on
that set, normalize it to length one, and match each of the 2,560 columns
of the smaller embedding to its highest cosine among the 4,096
columns of the larger embedding. Use the same IDs across models. Check
the mapping on the other 256 shared tokens with centering fixed to the
first set. Count collisions, reciprocal matches, whether the resulting
indices are in increasing order, and similarities on the second set.
Fit a control after shuffling the first set of labels in one model
with seed 87102. Always test on the unshuffled second set. Also try
using the first 2,560 columns in order.

The value projections of each corresponding full attention layer have
1,024 rows, four groups of 256. Without optimizing the row order, use
the chosen embedding matches to select and order the columns of the
larger projection. Compare the corresponding rows by cosine, and count
how often the same coordinate is the closest of the 1,024 in the larger
projection. Repeat using the other full layers of the larger model as
controls. Apply the same checks to the zero-based 19 and 23 layers at
each group separately. Each row is free to match anywhere. Compare
with the shuffled-label and same-index maps. This test uses no equations,
model activations or digit labels. Report scores and indices rather than
the raw parameters. Even a strong match would not recover a training
history or distinguish how any similarities arose.

## Comparison invariant to residual rotations

The first check on embedding columns matched very few individual residual
axes consistently, but corresponding value rows matched much more often
at the same layer than across layers. As a follow-up avoid fitting any
residual axes. For every value row, take its cosine similarities to the
768 rows in the other three groups at its layer. The resulting vector
is unchanged by any orthogonal change of residual coordinates. It omits
the entire group being evaluated, including the self dot product. Compare
the profiles to the 256 candidate rows in the corresponding group in the
other model. Count exact nearest-row matches under cosine at the same
layer, across all seven different layers, and after permuting each
group's 256 anchor coordinates independently (seed 1388). In the latter
control keep the candidate labels intact. This comparison assumes
a correspondence in the other groups and tests its extension to one
excluded group. It cannot detect a common function that uses completely
different coordinate labels.
