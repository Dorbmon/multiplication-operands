# Which inputs stop the two reads from changing a product in Qwen4?

We designed this follow-up after the results in [ACROSS.md](ACROSS.md).
All 491 transfers through the two blocks came on the 629 questions
whose multiplier was greater than one. With one as the original
multiplier, none of the 578 requests succeeded. Which other inputs
matter when the two values already carry the new digit?

## A matched comparison

Use all three-digit left operands through 333 outside the 1,207
contrasts and the original long panel. These are 74 of the inputs
in [IDENTITY.md](IDENTITY.md), previously used with smaller models.
Each n times 1, 2 or 3 has three digits. Use one target d in 4 to 9
per n, assigning them in shuffled blocks of six in ascending n order,
using random seed 275031. Test both the transition from 1 to 2 and
the transition from 2 to 3 on exactly these n,d. The requested
answer is always nd. Compare copying n, retaining each starting
product, producing nd and producing other answers. No correctness
filter in the primary scores. Require the terminating newline.

## Five choices

Change the right value in every head at blocks 27 and 31. The
two values come from the target question with the same left input,
so the source of the changed values stays fixed under all switches.
We use the entire value supplied to attention. The source question
contains the target operand, a change from the shorter donors in
the motivating observation. No source answer token is supplied.

For each adjacent pair of starting multipliers choose between them
independently at each location.

1. The input tokens, including the local n-gram lookup and all
   computations through block 26.
2. The key at R in block 27.
3. The block inputs at R for blocks 28 to 30.
4. The key at R in block 31.
5. The block inputs at R for blocks 32 to 39.

Each chosen input at R is the original state for that block and
digit. The sign precedes R, and there are no direct token lookups
after block 26. Indexed attention can see every causal position at
these sequence lengths. At both read sites replace R at the entry
to the attention block. After setting the value, only the key can
vary with this choice at the queries beginning at the equals sign.
At the next block the state of R is independently supplied again.
All calculations at and beyond the equals sign respond to these
interventions, on their own generated tokens.

Run all 32 choices for each comparison. Repeat each uniform endpoint
using a separate intervention that switches just the two values and
restores earlier head outputs through R. Run the same switching
machinery on the ordinary input itself and retain the baseline model
outputs. Compare five winners and the ten digit and newline logits
exactly. Check that the two routes to the endpoint with multiplier
two agree. The same trajectory cannot serve as its own duplicate.

## Comparisons

Test if the large gap is also present with the long value donor
and is greater between 1 and 2 than between 2 and 3. Compare
switching both keys with switching the other three groups. Test
their interaction. Compare gains from each group at both endpoints
and averaged over all 120 orders. Repeat for copying n. Use the 74
left operands as resampling units and retain both comparisons in
each draw. Report all 32 scores and variations on the same inputs
without the value intervention and with only one value changed.
The results concern the chosen interventions, not a general test
of a dedicated copying algorithm.
