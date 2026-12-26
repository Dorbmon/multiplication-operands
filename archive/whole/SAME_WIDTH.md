# Can decimal length or projection size explain the role of a head?

The operation comparison in [ROLES.md](ROLES.md) gave a reversal of
the two head pairs in both Granite models. A potential confound is
that all products in that comparison have three decimal digits,
while sums and differences have two. The two heads that share a
value also apply different output matrices. Equal inputs can produce
different lengths of residual updates. We designed the following
comparisons after seeing both sets of results and before this run.

## Common positions and decimal lengths

Repeat the operation comparison with two-digit left operands and
exclusively two-digit answers, including products. As before exclude
the earlier 99 left operands, the original 200 contrasts in either
direction and all development tens. This gives 86 unordered changes
with 21 left operands. Keep both directions. Repeat every question
after adding 100 to the left operand. The new left number, products,
sums and differences all have three digits. The token positions are
identical throughout. The right digits and both low digits on the
left are the same across widths. Use the original mixed examples.

Test the ordering of the two pairs and the cost of omitting each
pair from a change to every head. Include separate scores excluding
one in either slot because its product can be obtained by copying.
Score unfiltered and on the intersection with correct ordinary
answers to all three operations and both right digits. For a comparison
between widths also require all six ordinary answers at both widths.
Resample the original left number as a unit, leaving the two directions,
all operations and both widths together. All predictions use free
generation including the newline.

## The same right change through another head

For heads 1 and 12, keep the change in head 1. Send exactly the
change intended for head 12 through head 13 instead. The initial
attention probability and the change to the value are identical,
since the two heads use the same value group. Apply the output
matrix of the receiving head. Repeat after rescaling that head's
write to the length it would have had through the original output
matrix. Make the converse change from 13 to 12 alongside head 20.
All alternative components leave the corresponding recipient's other
head contributions unchanged. This controls the magnitude of the
individual contribution, not that of the sum of the two writes.
Also match the length of the sum as a separate control, by rescaling
both injected components together. Report the relative error after
rescaling. Measure the two methods on the two and three digit tests
and also on the 946 original requests.

If operation preferences persist after matching decimal lengths,
that difference cannot account for the pattern on these tests.
If substitutions through the other head still cost transfers after
norm matching, which projected direction is available matters for
these interventions. Neither result would imply exclusive or
context-independent use of a head.
