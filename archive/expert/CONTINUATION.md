# What happens after an impossible first digit?

The new digit in JOINT.md can be impossible for any multiplier. Does
that imply control over the rest of the product? A direct test is
to compare the free completion with an ordinary run supplied just
the first token that the joint change caused. We planned this test
after measuring the leading digits under both demonstration sets.

## Panel and controls

Keep all 398 test equations and all seven requests per equation under
both prefixes in JOINT.md. Use the same stored expert and lag means,
including the single example for class 8. Evaluate all 818 assignments
with an impossible first digit, all 1,598 with a possible hundreds digit,
and the whole set. Do not condition the primary counts on successful
first digit transfer. Also assess the conditional outcomes, reporting
their denominators. Never treat repeated requests as independent facts.

Use four branches. X replaces the response before the down projection
of M32 expert 135 at the equals sign. V replaces the contribution from
the multiplier to the A38 value convolution at the equals sign only.
Both is X and V together. None is the unmodified network. In Both, take
the actual winner from the corresponding intervention at the equals
sign (including an unwanted winner). In the remaining branches supply
that same first token. From this point, let all four branches complete
the answer greedily over the entire vocabulary on their own histories.
Thus None is the effect of supplied text alone. Both is fully free.
Also generate the unedited answer without forcing even the first digit.
Always score the numeral and newline. Both assignments are confined to
the equals position. Any subsequent effects must follow from the changed
states, generated tokens and the network's own response.

## Predictions and outcomes

If supplying the first token alone were sufficient for all subsequent
effects of the joint assignment, Both and None would give identical
continuations. Compare exact sequence equality, the two suffix digits
and the termination decision. Also count the target first digit with
the old two-digit suffix and newline, even when the resulting number
is arithmetically impossible. Count completions that are the product of
the fixed left input and *any* multiplier from one to nine, distinguishing
those that have the requested leading digit. A hit here is compatible
with a multiplier change, but by itself cannot establish one.

Check the old unedited first token, the assigned one and the individual
interventions against the full 9 by 9 assignment grid. When the first
digit was unchanged, the branch without the two interventions must
return the exact ordinary continuation. The staged calculation may
deduplicate identical token strings through block 32 before branching
on the expert change. Check that the state at the equals sign before
branching exactly matches the corresponding archived computation, that
the multiplier values are those of the unedited inputs and that an
independent ordinary forward pass agrees for each answer position.
Retain the raw four-token sequences and digit scores. Report results
separately for the two demonstration settings.

## Change after a pilot, before scoring continuations

We initially required exact equality at the output of block 32 between
an ordinary prompt run and a run with extra answer tokens appended.
An assertion failed on the first suffix position, so the pilot produced
no scored answers. We did not reuse that prompt state for the suffix.
The replacement calculation recomputes on every actual history from
the embedding onward. It groups identical token strings only through
block 31. It then applies X with the current route and current outputs
of all other experts, and V with the current convolution inputs at all
other sites. It must reproduce the original assignment grid exactly on
the initial prompt, including both original X and V activations, all
ten digit logits, and the full-vocabulary predictions. At longer
lengths it measures disagreements at the earlier position instead of
requiring its activations to be unchanged. It also checks all four arms
against separate forward passes on a subset for each sequence length,
with and without assignments.
