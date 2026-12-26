# Can one direction restore compatibility between the two sites?

This follow-up was designed after scoring [the two sources of a
subtotal](CHANNELS.md) and [changes at the equals sign](OPERATOR.md).
Keep all 264 assignments and both receiver backgrounds of the first
test in Qwen3.5-0.8B. The primary site is the entrance to block 13.
Repeat at input 12 and 15 to either side, and at the embedding as an
identity check. These comparisons reuse the cases that motivated the
test.

## A prediction with the arguments held fixed

At the equals sign take the state for (2+2)+0 minus the state for
(2*2)+0. Both give 4, the operands are identical and only the operation
token differs. Neither prompt is among the test expressions. Call this
vector v. Take the equal-subtotal average of sum minus product
differences at outer digit zero, as in the operation experiment, but
exclude the two subtotals p and q under test. Call this vector u.
Its arguments can differ between the two operations. Scale v to the
length of u. Neither change depends on the answer, the receiver's
outer digit c or the donors' outer digit h.

For each requested subtotal keep the inner expression I fixed to
one donor. Give E from the other donor of that same subtotal. The
direction toward the operation of I is negative for I from a product
and positive for I from a sum. Change only E in this direction.
The primary test uses v. Also try u. Compare the opposite sign for
each. From the matched pair of states try the changes that separate
the two sites, with the opposite signs as controls. Include an
unrelated direction from the contrast between the largest and the
smallest remaining subtotal, averaging the operations, removing its
projection on u and matching its length to u.

## Decomposing the exact change

The difference of the two E states at the actual source subtotal
and addend h is w. From the mixed setting replace just the projection
along u, just the orthogonal remainder, or both components. The last
reconstructs the original matched edit up to floating point error.
These three references have access to the other donor. Compare the
reconstruction to copying the matched E directly.

## Scoring

Generate both digits and newline under free decoding. For each
operation of I require both p+c and q+c on both receivers. Report
successes for each operation, for both, and within the cases where
the two matched runs succeed and both mixed runs fail. Report the
number of distinct (p,q), ordinary controls and overlap with the
earlier layout. Separate gains from losses against the uncorrected
mixed setting. A change might align a feature other than operation
identity. Even a successful repair cannot tell us that either site
by itself encodes the numeric subtotal.
