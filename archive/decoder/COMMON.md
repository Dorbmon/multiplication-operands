# Can two different writes convey the same signal?

In the original substitutions H7 and H8 access the same value.
The changes they make at the equals sign have a mean cosine of
−0.257, yet increasing H7's change nearly recovers the pair's
accuracy. H8 by itself rarely transfers a multiplier. We also
know how the eight-read calculation behaves with missing inputs
set to a fixed mean. These observations motivate the tests below.
We fixed this design before measuring the proposed projections.
The questions and both sets of examples have been used before.

## An exact split without fitting activations

Let A and B be the two 896 by 64 blocks of the output projection
for H7 and H8 at block 16. For a chosen nonzero scale s define

    D = A − s B
    C = (I − projector onto columns of D) A .

Thus the part of A orthogonal to D is also the corresponding
part of s B. At s = 1 the two heads write exactly the same thing
in this subspace per unit of attention, for every possible value.
All 896-vector linear receivers that assign the same coefficient
to both heads for every possible input are orthogonal to D.
The columns of C span all the part of this space accessible to
the two heads. This statement uses the Euclidean metric of the
residual stream. An invertible change of basis within the shared
value group does not affect the two spaces.

This property is automatic. Even unrelated full-rank matrices may
have such a common part. The real question is whether the network
uses it. We do not search over downstream performance. The primary
scale is one. Test half and twice that value, and the opposite
sign. Also replace B by BQ for each of five fixed random orthogonal
matrices Q in the construction only. The actual value change in
the intervention is always projected using the unrotated heads.
The random rotations depend on the chosen value coordinates.

## Actual changes in the model

Use ordinary prompt computation for each n times b. Give H7, H8
or both the change in the right value from n times d, with query
and key unchanged. Let x be the change in the output of attention.
At the equals sign and every answer query swap x, project x onto
the columns of C or give just its orthogonal remainder. Include
versions of each part rescaled to the length of x at that query.
Use each run's own attention, history and residual states.
For the two-head intervention at scale one the common contribution
should be exactly (alpha7 + alpha8) C times the value difference.
Check both this identity and the reconstruction of the full change.
Compare also with sending the entire sum of attention weights
through one output matrix or increasing the H7 change by 1.55.

Use all 2,510 test substitutions of the original three-digit grid.
Check unmodified prompts, individual changes, both changes and
the M20 controls against the independent NumPy implementation
where available. Compare some projected changes directly with
adding a change inside the two heads using their joint left inverse.
Generate freely in float32. Require the exact answer and newline.
Report all cases and those with both endpoints correct in this
implementation. Resample whole left operands together for paired
contrasts. The primary comparison is the common part against the
remainder and against alternative projections at matched length.
Test both demonstration sets.

In a separate test take every one of the 539 test equations.
Use a replacement by the overall mean right value in the 261
development questions. Project the resulting change with no
rescaling to test the loss of ordinary accuracy when neutralizing
one part. Keep every case.

## What happens after the read?

At the equals sign only, eliminate the confound of attention mass.
Let one head of the shared group write the value change at an
identical coefficient of one, then repeat at 0.1. Compare the
change from H7 with that from each of H8 through H13. Track the
cosine and size of the changes to each residual state, each new
MLP and attention write and the centered ten digit logits. Compare
with the two natural attention coefficients. Only a common history
makes this comparison meaningful. No answer token enters these
measurements.

Finally intervene on the route through M20 using a reference on
the generated history. Test restoring M20's input, giving only
the M20 input to the reference, removing just the direct change
in the input to M20, and delivering only that direct change to
M20. Keep its residual skip in the receiving run. Compare these
effects for both heads, their common part and its remainder. A
helpful projection need not be the only one. Similar effects on
a few answer logits do not imply that two writes are interchangeable
for other queries or other tasks.
