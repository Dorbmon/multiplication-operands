# Can the multiplier serve two different roles inside an MLP?

## Motivation

The timing and low-rank interventions in [the value split](../factor_split/DESIGN.md)
ask one head to send a common signal to every downstream receiver at a
given query. They cannot give two MLP channels at the same position two
different versions of the same read. Here we test a more specific
possibility. Do channels sensitive to a combination of the left tens
digit and the multiplier perform a different part of the multiplication
from those sensitive to the left units digit and the multiplier?

This plan precedes this experiment. The questions and sites have been
used in previous studies. The test is exploratory. Use Qwen2.5-0.5B
block 16, H7 and H8, and Qwen3.5-0.8B block 15, all heads. The latter
model often gives the new answer after one value change. Apply the same
procedure to all eight or nine MLPs starting in the selected block.

## Assigning channels using ordinary activations

Use development tens 2, 5 and 8, units 0 through 9 except 3, and
multipliers 1 through 9. This avoids the demonstrations in the original
prefix. Append each of the fixed two-digit strings 14, 37, 56 and 71
after the equals sign in turn. The strings give common histories,
independent of the equation. Use the three queries at the equals sign
and the next two positions. Check that the first prediction does not
depend on the later tokens. For one channel let Z be the activation
before the down projection, including the activated gate and the up
factor, on the full grid of tens a, units u and multipliers b.

At each query take D = Z minus its mean over b for fixed a,u and
history. Measure variation across a in D averaged over u, using
sample variance over the three a values followed by a mean over b and
histories. Compare with variation across u in D averaged over a,
using sample variance over the nine u values. Assign a channel to
the high term where the former is larger, otherwise to the low term.
The primary assignment is query dependent. Also freeze the assignment
made at the equals sign for all three queries. As a diagnostic, use
the separate effects of a and u after averaging over b. No product
label, logit direction, gradient or edit score enters selection.

Use the ordinary right values on the same development grid to compute
nine prototypes. Freeze the means and assignments for both test
prefixes. Retain the channel effects and the assignments so that the
scoring code can verify the allocation.

## Keeping one shared computation

Start with the original equation n × b. At the selected attention
read make two residual streams on exactly the same generated history.
The first uses the ordinary right value. The second uses that value
plus the difference between the prototypes for d and b. Restrict the
change to the chosen heads. The normalized query, keys and all other
attention contributions at this site are unchanged. For each upper
MLP evaluate the complete channel activities on both residuals. For
a high edit take the changed activity only for the assigned high
channels. Take the other channels from the first residual. For a low
edit reverse the choices. Apply the same mixed MLP output to both
streams so changes from earlier MLPs reach later ones. Share all
subsequent attention and recurrence writes by making the input to
those operations the mean of the two residuals. Use this mean for
final normalization too. Test using only one or the other stream
instead of the mean for those shared inputs.

Thus the residuals differ only by the direct read, up to numerical
rounding. Neither branch gets to see the other branch's preferred
answer token. There is one free output for each edit. Apply the change
at all three digit queries and restore the ordinary value for the
newline query. Earlier generated states persist. Use float32 with
TF32 off. Compare with ordinary generation and changing all channels
and shared inputs together. Also test a direct read from the actual
alternative prefix, without a prototype. Keep the original and target
ordinary generations and compare the controls with the native
single-stream intervention on the same batches. Record numerical
checks through every MLP for the residual difference.

During the first run the native reference failed its comparison.
The source of unchanged heads was following its own output after
the first query, so the two sets of heads could see different tokens.
We stopped that run and corrected the reference to use the generated
history of the changed stream for both sets of heads. The reported
runs use the corrected reference. No allocations or targets changed.

## Controls and targets

Use the [six distinct tens panel](../factor_split/split_plan.py)
of 672 directed cases, all of them and separately those correct at
both ordinary endpoints. Let n = 10a + u. For the high change require
10ad + ub, and for the low change require 10ab + ud. Both must be
correct through newline on the same case. The alternative uses
a − 1 and u + 10. It gives the same two ordinary products. All six
possible tens digits differ within a case. Report the tens predictions
separately. A correct tens prediction can follow an incorrect leading
digit. Score directional and paired changes, including cases where
both the full read and the opposite direction of the full read
work. Compare original and new demonstrations.

Compare three seeded permutations within each MLP, using the same
permutation at all queries. Compare replacing the binary assignments
by their layerwise proportion, giving all channels in a layer the
majority assignment and giving each layer just one assignment for
all three queries. Compare splitting by query only. Test the four
patterns that use the changed read at the equals sign in the high
intervention and the complementary pattern in the low intervention.
Evaluate the reverse ordering as well. Layer and query controls
measure whether apparent success requires channel-level resolution.
The mean, original and changed inputs to shared operations are
separate comparisons. The main analysis uses the mean with the
query-dependent channel assignment.

Success would be evidence for independent use of a read under this
specific construction. It would not establish the existence of an
independently transferable numeric partial product. A null result
would leave other sites, subspaces and channel assignments open.
