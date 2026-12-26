# Does head 8 combine the two operands through attention?

The development calculation in decoder/choose.py favored giving H8
the two left positions and R, and H7 only R, in its eight-connection
selection. This motivated a test with real donor prompts. We know the
earlier read results and the first few examples with a fixed question.
We specify these new tests before running them. The arithmetic cases
have been used for other tests. We make no claim of fresh inputs.

## Two inputs, one attention denominator

Use Qwen2.5-0.5B in its original bfloat16 layout with two sets of
demonstrations. Use the established two-operand panel with 200
rectangles under the original demonstration set and 918 others with
three new examples. Generate from the original nb. Obtain entries at
T and U from mb and entries at R from nd. The joint source md is
used for a separate ordinary-answer check only. Every output column
differs between all four true products.

At block 16 change the paired keys and values seen by H11 at T and U,
H10 at U and H7 at R. This is Four. Allow changes from the same three
positions in every head other than H8 in a second comparison. In
both comparisons vary H8 over all subsets of T, U and R. Compare
the effect of adding R with and without the left entries. Compare
the same interventions at all queries starting with E, not just
at the query predicting the hundreds digit. Check a third condition
adding just H0 at U to Four and all three H8 entries. This gives
the eight connections from the earlier development selection.
Also supply only the left or only the right in Four, with and
without H8 at the corresponding positions. A separate control
changes R in H7 and H8 without changing the keys.

For each H8 query keep its rotated query and all unaffected K,V
entries intact. Let z, l, r and j be the head outputs with neither
source, just the left, just the right and both. Evaluate each sum
and normalization in float32. Write dL, dR for the change in each
source's unnormalized attention mass divided by the original total
mass. The mixed term j minus l minus r plus z is exactly

    -(dR * (l-z) + dL * (r-z)) / (1+dL+dR).

Check this identity on every original equation and continuation
query in the joint H8 branch. Compare to using just changed values,
where dL and dR vanish and the two contributions are additive.
Also test changing only the keys. Record the RMS magnitude of
the mixed term relative to the full H8 change, both at head output
and after its frozen output projection. Compute the reference head
again from its grouped values and compare it with the native kernel.
Add each change to the native head output before projection and
round once to the model dtype.

## Causal effects

Test the additive replacement l+r-z, the complete change j and
twice the interaction in place of H8's actual combined read. All
later layers and queries can respond. In the two principal four-read
and all-other-head conditions, intervene on the input to M20 under
synchronized generated histories. Retain the full read while
restoring that input from the additive comparison. Also make the
converse intervention. Repeat with the no-change H8 branch as
reference to distinguish the whole H8 change from its mixed term.
The skip surrounding M20 remains in its original branch.

Every prediction is free, full-vocabulary and scored through the
terminating newline. Report all rectangles and the restriction
to four correct ordinary products. Record gains and losses with
paired resampling of original left inputs. A difference of
success rates between successive changes is an output statistic
and can arise even with additive head responses. An exact mixed
term within a head need not improve any answer.
