# Can the output matrices nominate a block before running any arithmetic?

In Qwen2.5-0.5B we found that the output matrices of several
heads sharing a value at block 16 look very similar or opposite.
Among the 48 key–value groups the top two by leading eigenvalue
of the matrix of pairwise cosines were both in that block
(0.620 and 0.584 as fractions of trace). The largest individual
absolute cosine occurred elsewhere, at block 20. We know the
timing scan results on the eleven checkpoints including Granite.
We wrote this protocol before looking at these matrix statistics
outside Qwen2.5-0.5B.

## Two predictions on models outside the original scan

Use Qwen2.5-1.5B and Qwen3.5-2B at the revisions in the local
snapshots. Neither has been part of our eleven-checkpoint timing
comparison. Before running the comparisons on these two checkpoints,
record the winning blocks using only their attention output matrices.
The hypotheses are that the primary block coincides with the largest
fall and with the best right value read, for each model.

After recording both predictions, run the original 54 development
contrasts with the same unwrapped demonstrations. Apply the same
tests at all block boundaries and at the individual reads. Include
every block, including recurrent blocks. Compare both winners with
the frozen prediction. Then rank the heads at the strongest read
and use free generation on the 200 test contrasts as in the main
comparison. Also test all heads at the matrix prediction, whether
or not the block is correct. Count the exact integer and newline.
Keep a separate table for these prospective tests. A near miss is
a miss. The two additional models are related to ones seen during
development, so this is a check within model families.

## Rule

Use the stored output projection of each softmax attention block.
Let a group consist of the g query heads sharing one value.
Write the columns for one head as a matrix. Normalize that matrix
by its Frobenius norm. Let R be the g by g Gram matrix of these
normalized matrices, so tr(R) = g. Use

    (largest eigenvalue of R − 1) / (g − 1).

It ranges from zero for orthogonal matrices to one for collinear
matrices, including opposite signs. Average over the groups
within each block. Pick the block with the largest average,
breaking ties toward earlier blocks. No activations, prompts,
answer labels or interval of preferred depths enter this rule.
It is invariant to shared orthogonal changes of value basis,
not arbitrary rescaling of the value coordinates. This describes
output weights. It does not account for gating or how much
attention each query pays to the question.

For the other models compare rankings descriptively, keeping the
same rule. Include blocks with local or global attention and use
the group size actually present in each. Exclude models with no
groups of two or more. Recurrent blocks have no such group in
this analysis and receive no score. Report a winner outside
the scored set as a failure. As controls report the single highest
group score, highest absolute head cosine and a count-independent
relative-depth guess at two thirds of the total blocks (zero-based,
closest eligible block, earlier on ties). Also record the primary
score at every eligible layer. Report all misses.
