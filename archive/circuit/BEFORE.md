# Which heads supply the earlier multiplier?

## Motivation and scope

In [CONFLICT.md](CONFLICT.md) a competing early multiplier damaged
performance even when neither multiplier was one. All joint wins by
the early multiplier occurred when at least one input multiplier
was one. Earlier access at blocks 10 and 14 mattered most in that
analysis. We plan to trace those two blocks to individual heads.
This plan was written after seeing those results and before running
the head experiments. The same arithmetic examples recur.

## Identify one head per block

Keep the same constant questions, independent operand sources,
unchanged sign, variable skip, fixed earlier inputs to the query
and answer memory at block 16 and free generation. A head that
reads the requested multiplier receives the key and value for that
digit from our right-only prefix. A head without this access reads
the background key and value. The choice applies at each answer
query. Every attention computation uses its own query and its
own answer history, including earlier effects on the keys and
values of answer positions. Split the grouped keys and values for
the right operand just before their use in attention.

Use the 261 equations from the decoder development panel and the
original examples. On this panel, test each of fourteen heads at
each of blocks 10 and 14 in both directions. Give only this earlier
head access to the requested multiplier. Then give all earlier
heads except this one access. Rank by the number of exact answers
under both backgrounds when given the head minus the count without
it. This ranks by the sum of the addition gain and removal cost up
to a constant. Resolve ties by smaller index. Select the first
head in each block and keep these choices for all further tests.

## Check on the 539 questions with other left tens

Repeat the single-head comparison, now with both layouts. Include
the pair and their complement, both entire blocks and both entire
blocks except these heads. Vary the key and value of each of the
chosen heads independently in two settings. First the rest of the
earlier multiplier entries all use the constant right operand.
Then they all use the requested right operand. Compare all sixteen
settings within each, both jointly across backgrounds and for each
one. Check the all-on and all-off endpoints for either block against
the earlier observations, including both complete blocks, their
complement, matching and fixed earlier digits.

Report exact products with newline and all generated token IDs.
Give separate counts for a requested one and for larger digits.
We will also set the earlier right operand to one at just these two
heads, at the other earlier heads, or throughout. On requests with
a multiplier greater than one, compare copying the left number with
obtaining the product. Compare the roles of key and value in this
test too. Use paired resampling by left operand for gains, keeping
the multiplier and background comparisons together.

This procedure can find a route supporting the effect of the
earlier right operand in this constructed task. It cannot by itself
show how often the same route matters on ordinary questions.
