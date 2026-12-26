# Where does the gain from assigning the same digit twice arise?

In the original run in JOINT.md, changing M32 expert 135 and the preceding
A38 value input together increased the requested digit's margin over the
original by 2.97 logit units more than a sum of the two individual changes
would predict. With additive predicted logits 772 of 2,786 assignments
win, compared with 1,985 in the joint condition. A difference in argmax
alone could be a threshold effect. The margin is different as well.

Use every one of the same 2,786 assignments, drawing on the original
condition and repeating with changed demonstrations. Report the same
comparison on the 818 assignments impossible even with shorter answers.
This is exploratory work. All interventions below are at the equals sign
and address first digits. The assigned class is externally supplied.

## Identities

For each receiver and request use four ordinary runs of the assignment
protocol. Let 0 be the unchanged baseline, X the expert mean alone, V
the value mean alone and J both means. For a state Y write I(Y) =
Y_J - Y_X - Y_V + Y_0. All four states have the same prompt before the
equals sign. I is identically zero at the entry to B38, since V only
affects a convolution inside B38.

Save Y after the attention and the MLP at B38 and B39. Lump any residual
addition rounding into its corresponding update. Let D_j equal the change
in I when passing through that update. Then the sum of the four D_j equals
I of the final residual. This partitions that mixed change by the point
at which it was **written**. A later module can copy a previous change or
depend on a change at more than one earlier module. This partition is
not intended to identify the site where each part originated.

## Interventions

1. Add all sixteen subsets of the D_j to the final additive prediction
Y_X + Y_V - Y_0 and apply the actual final gated mixer and unembedding.
Check that keeping all reproduces the joint ids and digit scores exactly.
Partition the difference in target margin between keeping all and keeping
none by averaging over all 24 insertion orders. Report separately the
difference between no D_j and the additive **logit** prediction. This
last difference includes the final residual rounding, final mixer,
projection and arithmetic precision. The score decomposition must close
for every individual equation. Repeat with full-vocabulary target hits.
2. In the joint run, replace the state at just one cut by Y_X + Y_V - Y_0
at that cut. Recompute the remainder normally, preserving all earlier
positions. Compare cuts after A38, M38, A39, M39 and at the input to
the output projection and gated normalization of A38. Include the
convolved value as a still earlier cut. Values supplied through the lag
and at the current query can interact already in the SiLU of the
convolution. This test asks when the mixed response must already be
present in the forward computation. Report margins and scores for all
these interventions, even when recomputation improves the result.
3. For each of the four residual writes additionally subtract D_j from
the joint residual at that point only, retaining previous interactions
and recomputing subsequent updates. The two definitions coincide after
A38. Check this identity and the late additive-state identity. Keep
the four unedited trajectories as independent controls and check all
digit logits and full-vocabulary winners against the earlier run.

All averaging over equations for a fixed prefix uses one row per
receiver and requested class (398 receivers times seven classes).
For descriptive intervals resample the 58 complete left operands, or
the subset entering the stricter panel. Do not claim independence
between equations with the same left digit, expert or requested class.
