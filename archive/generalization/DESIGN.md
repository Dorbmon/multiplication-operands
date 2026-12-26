# Frozen predictions across arithmetic contexts

The following protocol was set for the original nine checkpoints. We later applied it unchanged to the two Granite checkpoints, after their separate [timing prediction](../whole/GRANITE.md).

After the common site selections and the sensitivity analysis we
return to the question of external validity. The study is exploratory.
All nine checkpoints, earlier sites, and tokenizers are fixed before
scoring this new comparison. Use one new common prefix, exactly

    24*7=168
    56+6=62
    82-8=74

with a newline after the last line. For every checkpoint keep the
same visible text, plus the ordinary Gemma BOS token. Use the same
99 undirected contrasts across five ways of asking the question.
The left two-digit number n uses test tens. Exclude demonstration
endpoints from the first study and all undirected pairs from the
200-item site test. Facts and directions can overlap other studies,
including the exhaustive Qwen2.5 analysis. Require three-digit
products, two-digit sums and two-digit differences. All three
operations must change their most significant digit. Keep the
complete resulting set of 99 and draw one of the two directions
with seed 42076. Use that direction for every checkpoint and task.

Change b to d in n*b, n+b, n-b, b*n, and n*(40+b). The last prompt
is written as a literal two-digit number such as 47. All answers
have four digits in this last condition. The read position is the
changing token, including the whole right operand in a tokenizer
that combines both digits. For the reversed equation this is now
a token on the left. All later positions may respond. In particular,
the head restrictions in that condition include positions before
the equals sign. The multiplier trials with the original syntax
and the reversal have identical intended products.

Use every depth to rank the fall between adjacent residual
insertions and the strength of an isolated value change, with
the original tie break by the mean margin at the first position
at which the two targets differ, then the lower block number.
The site of the earlier multiplication study is frozen for the
head scan and MLP interruption, even if it loses the new search.
The primary prediction is that this site is again the strict
winner of both scans on multiplication under the new prefix.
The other four tasks test its limits. We do not assume agreement
for a different operation, a different side or a longer number.
Report the number of clean paired answers in each case, raw as
well as conditional counts and any ties. If a selection has zero
successes treat the corresponding site as uninformative.
All scores use the causal candidate test with the full vocabulary
and a mandatory newline. We do not count a later prediction on
the supplied history once an earlier prediction has failed.

## At which query does the reversed digit enter?

In the first Qwen2.5 scan the leading single head at block 16
changed from H7 to H11 on reversing n*b to b*n. Its selection uses
that exploratory reversed panel. Test the prediction using the 200
original test contrasts, excluded from the 99 directions, and keep
the new mixed prefix. Compare both orders under free generation,
including a common eligibility filter. No other digit changes in
the visible input.

Use synchronized reference copies to distinguish access before
the equals sign from direct reads at the equals sign and generated
positions. The reversed source is first in the equation and could
be relayed by an intervening input. Restrict H11 in this order and
H7,H8 in the original order. Check the converse with an early
change in the first MLP. Return just the value contribution to
the old digit, including a control doing this only at the answer
queries. Also give each read the same digit from the opposite
position while leaving the reading head and its attention weights
in place. A positive result can indicate reuse of a digit input
even when the appropriate head changes. A negative result can
reflect incompatible position or context. Test the same opposite
positions with the old digit. All numbers are freely decoded,
through the first newline.

## Tracing the reversal in Qwen3.5-0.8B

With the single digit on the left in the 99 examples, the fall
between the inputs of blocks 14 and 15 was 43. The fall at block
5 was 42. The strongest isolated value read remained at 15 with
18 successes. On the 200 original contrasts, test the hypothesis
that information from the single digit S (leftmost) can reach
other positions before the softmax read. The operator O immediately
follows S, followed by the tens and units tokens T and U.

At every block give S the original or changed state. In softmax
attention this changes its key and value. In recurrent layers let
that choice control the state update at S. Independently choose
which input at S enters the convolutional outputs at the following
positions. The three switches are query and key projections,
the lag-one value going to O, and later lags of the value going
to T and U. Thus there are five independent binary changes. Test
all 32 combinations in the intact generation and compare the
original and changed prompts with the all-off and all-on
reconstructions. This follows the presence of information at
other positions without requiring an answer token to be copied.

Also switch all five signals starting at 5, 6, 14 or 15 to
measure both candidate boundaries. Return O or T,U to their
original input at every block, and test changing only those
positions as a converse control. Check whether changing only
the value read at S, O or both at blocks 15 and 19 can produce
the effect. Use only single-position pre-output interventions,
keeping all input queries through U unchanged for these last
comparisons. The source tokens themselves never change. Keep
all previously fixed sites even where earlier screening had zero
hits. Report the original 200 and the 99 exploratory examples
separately. Require complete greedy output through the newline.

## Can the same shift write a digit into a different kind of token?

In early batches of the reversal study changing the values at S
and O together at block 15 appeared much more effective than
changing either by itself. Test the result on new directions and
a new prefix. We freeze the block, positions and the earlier
formula test without using answers to choose settings.

    5*39=195
    65+9=74
    86-7=79

Reserve the original 54 development and 200 test directions and
the 99 mixed-prompt comparisons in both directions. For every
two-digit n with at least one remaining pair of nonzero digits,
sample up to two unordered contrasts with distinct hundreds digits
and three-digit products, with direction chosen at random. Exclude
the multiplication demonstrations as endpoints. The new contrasts
can reuse some facts and are part of the same small arithmetic
domain as before.

Change only block 15's values for S and O from the equals sign
onwards. Check a swap of these values separately and together in
each of the eight query heads, all eight together, the complement
of each head and the original right-hand pair. Always restore input
queries. Compare live values with a lookup from prefixes ending at
the operator, without n. Test a source with a plus sign. To trace
the causal origin of the value at O, run only the prefix b* and
change the lag-one value from b at O to that from d before block 15.
Try only the first two and only the later recurrent blocks.
Also restrict to 512 channels selected using the earlier gradients
at inputs ending in zero, a layer-matched random set and their
original 512 channels' complement.

A more specific transfer prediction uses measurements from pairs
of adjacent number tokens under the ordinary multiplication
demonstrations. At each recurrent block before 15, take the
average coefficient and nine fixed codes from the tens-to-units
test. Add the precomputed response difference for those two
digits to the current recurrent read at the multiplication sign.
Use these modified values at O, and the value for d from the same
original tens calibration at S. Thus the calculation of this
intervention sees neither d* in the current context nor a changed
equation. Compare with the opposite change, the same manipulation
at O alone, and directly adding the mean change of units values to
the operator value at block 15. These controls separate transport
by an upstream computation from similarity of the final values.
Report exact complete free answers and failures of the controls.
