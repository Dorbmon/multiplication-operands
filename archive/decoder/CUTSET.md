# Can a restricted set of reads generate whole products from separate inputs?

The independent inputs in the full project's `circuit/PARTITION.md`
and the earlier heads in `circuit/BEFORE.md` motivate an end-to-end
test. Using a fixed background allowed individual components to be
isolated, but outcomes depended on which background we used. Here
we remove the fixed question, keep the two operand sources separate
and allow selected input reads in any of 24 blocks. We have seen
the ordinary test questions and results of the related interventions.
The following design precedes evaluation of this calculation.

## Information the computation can receive

Use the hash-checked Qwen2.5-0.5B weights and NumPy. Start from the
fixed examples. The three left entries come from processing the two
left digits and the asterisk, ending before any multiplier. The one
right entry comes from a nine-row table indexed by the multiplier,
averaging the right position over 29 development left numbers for
each digit, stopping before the equals sign. For a given prefix,
every new left number uses the very same table. No prefix contains
a test equation. No arithmetic answer or arithmetic label is needed
to prepare the table. Include a comparison with the ordinary model
calculation in a separate run.

At 24 blocks, 14 query heads, and four positions there are 1,344
opportunities to read the inputs at an answer query. Each permitted
connection supplies both key and value to that head. Every other
position uses its fixed mean over the 261 development prefixes.
Connections apply from the equals sign at all queries. Compute the
whole answer with all attention over examples and answer positions,
all feedforward layers, and the original final normalization and
vocabulary weights. The only generated tokens seen are those of
the calculation itself. Compare the integer and newline against the
true answer after generation. Also compare to the full model,
including shared mistakes.

## Select without answer labels

Under the original demonstrations measure the error of replacing
selected inputs by averages, based on the 261 development cases
with the same 29 left numbers and nine multipliers. At each head
and block try every one of the 16 subsets of positions, keeping
the query and memory from earlier answers at the values in the
unrestricted independent calculation. Score the squared norm of
the change after the head's output projection. Sum over examples
and four steps. This comparison measures local changes. It does
not include cancellation between heads or amplification downstream.

Minimize the sum over heads under an exact budget by dynamic
programming. Include the smallest budgets reducing total squared
error by 50%, 75%, 90%, 95%, 99%, 99.9%, 99.99% and 99.999%.
Keep the choices fixed across both sets of demonstrations. Include
the best sets of four, eight, 16, 32, 64 and 128 connections.
The original numbers of reads achieved under the earlier tests need
not suffice in this comparison.

## Test with 539 questions, six left tens and two layouts

Generate freely using each selected set on every question in the
decoder test. These are the same equations as before. Hold the
original thresholds even if the fitted performance is poor. Also
test the complement of the 99% and 99.9% sets. No selection on
test accuracy. Resample left numbers together to compare the
results of a restricted and unrestricted calculation. Include
separate counts for the same answers as the original network,
agreement on its errors, and the intersection over layouts.

Use all independent inputs and the 99.9% setting as backgrounds
for block ablations. Remove block 16's operand reads or retain
them alone. Compare allowing only the two right reads in H7 and
H8 at 16 with allowing every other right read. Omit the left
number reads of H8 at 16 or just one of the two multiplier reads.
Remove the earlier right reads in block 10 head 4 and block 14
head 13 together. Remove all early right reads or all late right
reads. Use both keys and values for each comparison.

The result bounds the connections supplying the inputs in this
particular calculation. The model still performs all other
computation on its own answer positions. This cannot by itself
identify a minimal or unique algorithm.
