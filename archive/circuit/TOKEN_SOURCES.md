# When do local interactions matter in a complete answer?

The interventions in SOURCES.md distinguish a source from its response
to earlier interactions at the equals sign E. We know these and the
SENDERS.md results before this extension. We ask if the balance changes
as the model predicts the later digits. The test inputs have appeared
in other analyses. The following protocol precedes this new run.

## The state of a causal layer

Use the same 200 and 918 rectangles, prompt layouts, seven key and
value reads, Qwen2.5-0.5B weights and float32 computation. For every
edited generation run four companions at each step. The first three
read neither, only the left or only the right operand from the donors.
They follow the generated tokens of the edited joint run, including
incorrect digits. All five copies have identical prompts before E.
All read changes affect only the query heads, never their stored
prompt entries.

For each sublayer consider its residual input as the whole sequence
beginning at E and ending at the current answer token. Its output is
a causal function of this sequence with a fixed earlier cache. At a
single position f can therefore include all dependencies on the earlier
positions of the same sequence. As in SOURCES.md compute x+ by adding
the left and right input sequences and subtracting the base sequence.
The fourth companion computes f(x+) at each layer. Feed it x+ before
the layer's input normalization at every query. Its cache in every
attention layer then contains the projections of the additive inputs,
including the preceding answer tokens. Do not form its keys or values
by adding already normalized projections.

At a chosen site and query change only the joint branch. Omit means
remove the local term f(x+) minus f+. Stop means remove the response
f(xJ) minus f(x+). Both changes together replace the write by f+.
Also remove just the local gate times up cross in one MLP or in all
upper MLPs. Change the write, preserving the residual skip. Test the
same sites as in SOURCES.md, treating later attention sources together.
Include the comparison using only the cross as the local source, with
the attention sources turned off.

## Timing, scoring and tests

Intervene when predicting only the hundreds, only the tens, only the
units, or throughout the four predictions. Also use the four possible
multi-digit subsets (two or three queried digits excluding newline)
for joint removal of local sources, joint removal of responses, and
retaining just the cross as an interaction source. The preceding tokens
must be identical to the unrestricted joint generation through the
first changed query. Capture the selected IDs and ten digit scores on
the full vocabulary run. Verify agreement of all counterparts to the
first-query interventions in SOURCES.md.

Report counts of exact joint products through newline, and of correct
individual predictions given that the unmodified joint run has reached
the required prefix, separating first, second and third predictions.
Also score all interventions on the same cases where the seven reads
produce the correct full answer, and without ordinary filtering. Compare
interruptions in M20, M21 and M22 within a query by resampling the left
number. Include all other sites regardless of their effects. A large
change in a later digit can depend on earlier generated text and
activations. It need not reflect a new computation of a digit product.
