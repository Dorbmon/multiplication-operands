# Does gain account for cross-checkpoint transfer?

The 4B recipient gave 199 exact answers out of 200 with unadjusted
9B-Base block 19 value means and 181 with its own. Scaling the centered
9B means to match the 4B and restoring the 4B mean gave 185. The
original cross-checkpoint design cannot identify the contribution of
the average, centered length, and orientation separately. The present
design follows inspection of those 4B results and the geometry, before
scoring the reverse edit.

Use exactly the same development-only value tables, shared 200
directions and causal target scoring as in BRIDGE. Use one site (all
heads in block 19 after R). Split each group of the table of nine
means into three parts.

* M is the average vector across digits.
* L is the Frobenius norm of the centered table.
* D is the entire centered table divided by L.

Use the recipient or the other checkpoint independently for each of
M, L and D. Use the same choice in all four groups, with each group
retaining its own values. Compare switching L on each fixed pair of
M, D choices including native M and D. Check each original endpoint
in this layout. Also multiply the recipient's own centered variation
by 1/4, 1/2, 3/4, 3/2, 2, 3 and 4 with M and D fixed to its own. Use
the correct and shifted label under both gains with the donor's M,D
and under fixed gains with the recipient M,D. Report first and exact
answers, original versus requested first digit logit differences and
paired exact differences resampled by left operand. Include the
unmodified recipient, own target, identity edit and a change affecting
only reads after E. A lower gain could weaken an otherwise valid edit.
A higher gain can override evidence for the original operand. This
does not make a high-gain edited state an ordinary representation.
