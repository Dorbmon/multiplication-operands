# Which query uses the earlier multiplier change?

All six earlier free runs on common hundreds are already available.
With the equals position changed only after the main transition, the
9B model returns the old units digit on 188 of 292 requests where
the split intervention succeeds and both generate the same leading two
digits. The same count in Qwen4 is 8 of 300. Holding the text fixed
leaves two explanations for a role of the earlier change at R.

1. It changes the states produced at the first generated digit. The
   model can carry this information to the next query.
2. It changes how the prompt is used at the next query, even with the
   first generated digit's states held fixed between blocks.

This is a follow-up on these very inputs. The design below precedes
the new interventions. The models, development choices and all 300
directions per model are fixed as in the common-hundreds experiment.
Index all blocks and heads from zero.

## Two switches

The model has the original prompt ending at E. H denotes the position
of the common hundreds token and T that of the new tens token. The
hidden state at T predicts the units. In each block supply a changed
prompt state at the input only, always restoring the ordinary prompt's
states at the block output. The early change gives R through the main
transition block i inclusive. The late change gives E after i. Late
and Split are unchanged anchors, using the late change alone and
both changes respectively.

In both new interventions give the late change. In Relay give no
early change but replace H at every block output with the state there
in Split. In Direct give the early change but set H after each block
to its state in Late. H begins at the same token embedding. This
creates a two by two design with the anchors. A path classified as
Direct may involve a recurrent update at H *inside* one block or a
shared key or value. What it excludes is transmission of the change
between blocks by the residual at H. H is named for a token position,
not an attention head.

## How much does one read explain?

Keep H fixed to Late. Compare Direct with giving the early change at
i alone and everywhere in the early window except i. Then change
only the value read from R by the query at T in block i. Select the
two highest scoring heads from the original different-hundreds
development study. Test each, the pair, their complement and all heads.
Restore original value reads by the same groups in Direct. For both
directions compute each change with an extra copy whose block input
matches in full. Only this copy receives a different R value. Transfer
heads at T just before the output projection. This avoids propagating
changes via shared key/value buffers to other layers. The mask for
the identity transfers zero heads. Test for an exact logit match.

## Scoring

Score candidate digits and newline causally with the same full-vocabulary
argmax as in the development comparisons. Recheck clean equations on
both suffixes through the first two predictions, the first prediction
for each arm and the timing and identity controls. Check equality
between copies following a fixed H source. Keep the unit scores for
all 300 directions even where an earlier decision would have diverged.
They measure the response to a supplied correct prefix.

The main comparison uses the same rows in every arm. Require both
ordinary equations to be exactly correct, both Late and Split to
generate the correct first two digits and Split to finish the target
answer, including the newline. On these rows all four paths reach the
units prediction on the target prefix. Count correct units and returns
of the old units digit. Separately use all such rows where Late gives
the old units digit to compare the two proposed routes on the same
failures. Report counts on the entire panel as a control, and the
number of changes in anchor classifications since the free runs.
Keep counts descriptive with reciprocal directions and repeated
multiplicands. Matching on Split selects for a response to the edit.
