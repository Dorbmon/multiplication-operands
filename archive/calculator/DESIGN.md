# A generative test of a restricted arithmetic computation

The fixed-slot experiment in circuit/decoder.py recovers 237 of 398
three-digit products when it permits the first generated token to affect
the next query. It almost never emits a newline after two digits.
Fixed prompts allow a separate left lookup to work better but retain a
particular recipient throughout. This study tests whether the upper
eight blocks can run on their own, with means or operand-specific
entries for the pre-answer keys and values.

## Inputs

Keep the original prefix and test split. For every layer from 16 through
23 prepare a constant cache before the equals sign. Average over the
same 261 development equations as the early study, excluding 23 as a
left operand. Separately index the multipliers by b, averaging 29
development contexts each. Left inputs come only from strings ending
before the operation, on all 90 left prefixes. A tens entry depends
on one digit. Compare a joint left entry at the units position with
the average entry for a unit over the three development tens and an
additive completion that excludes the requested cell from its row.
No table from a test equation includes both the left and right input.

## Generated tokens

Use four consecutive queries starting at the equals sign. The input
to block 16 at each query is an average residual, estimated separately
from the cache. Start with a fixed set of 27 development inputs. Force
every possible 0, 1, 2 or 3 digit history in the same input distribution
without using answer labels. Include leading zeros. Compare the lookup
indexed by the model's own history to the smaller version that keeps
only the current token and position, averaging uniformly over older
digits. Earlier generated keys and values from blocks 16 to 23 are live
and must include all earlier queries in that branch. The predictions
are full vocabulary greedy tokens, with exact comparison up through
the first newline. An unexpected token at any earlier point makes the
prediction wrong. No answer length or true answer prefix enters the
calculation. Backgrounds are built before any comparisons. The natural
model is run in separate calls for agreement and validation.

## Comparisons

Compare giving the appropriate cached values, keys or both at 16,
every later layer, and all layers. Use the same development inputs for
selecting small variants and report every corresponding test count.
Check the implementation with a full native cache and the native
residuals on the current generated history. Measure agreement across
the entire test grid, including shared errors. Intervene on each input
and on the MLPs. Treat this as an exploratory mechanistic test. There
are no new held-out left tens relative to the rest of the paper.

## Reducing the source reads

In the all-head reconstruction supplying the operand-specific keys and
values at block 16 alone gave 226 development products and 477 test
products. Seek a smaller set of reads in that computation. On the
development split start with all 42 source-head combinations. T, U
and R are available separately to each of the 14 query heads using
the original key--value grouping. Omitting a read sets both its key
and its value to the corresponding development mean. Try all single
deletions at every step. Maximize retention of correct answers from
the full start, then total accuracy. Break ties by the lowest deleted
edge in source order T, U, R then head index. Stop after testing the
first step at which no choice keeps 90% of the original successes.
Evaluate the last passing sets for 95% and 90% on held-out tens.
Do not use test trials to select the set. Include complement, key,
value and individual omissions.

## Restricting what can respond after the four input reads

Use the 90% development selection (four reads in three heads).
Build a second computation with no operand-specific caches at any
site. Use this as a table of attention and MLP outputs indexed by
the prefix of tokens actually generated. The same prefix always
has the same reference activations across every operand. Start with
all eight MLPs live and let the attention heads after block 16 take
their outputs from this table. Add the head whose live output restores
the most development successes of the four-read calculation with full
attention. All keys and values of generated queries remain live for
an enabled head. Break ties by total accuracy and then block and head
index. Stop at 90% retention or 12 additions. Also test the earlier
three-head proposal at block 22.

For the selected heads try all subsets of the eight MLPs, including
the empty set, the full set and M20 alone. Use reference writes indexed
by the same history for omitted MLPs. Choose the smallest set retaining
90% of the selected head computation's development successes. Break
ties by retention, total accuracy and increasing binary mask. Include
individual omissions and controls in the final test. Report the loss
at each stage against its actual predecessor. The thresholds cannot be
multiplied to give a bound relative to the intact model.

We will check which history dependence can be removed by using either
the token alone or constant averages for the omitted components.
This tests the need for specific background computations. These are
empirical restrictions of one reconstruction, with no claim that a
selected set is the unique or globally smallest set.

## Testing joint contributions of later heads

The forward search reached its budget before meeting the 90%
development retention goal (192 of 222). It even chose several
heads that individually gave no gain. Test interactions by searching
all 128 subsets of the seven later attention blocks first. Use the
fewest blocks with at least 95% retention of the original 222, then
maximize retained successes, accuracy and finally prefer the smaller
bit mask. Starting from all heads at those blocks, try every single
deletion at each step and keep the best one by the same scores until
no further deletion retains 90% of the original 222. Use all MLPs.
This is a fresh exploratory procedure on the same split. It has no
guarantee of finding a global minimum.

Freeze those decisions for a new prefix with three solved facts,
already used in the timing experiments. Recompute only constants
and input tables. Use exactly the same four initial reads and selected
late heads. Also test earlier variants, individual heads, omission
of each MLP, using only the previous generated token to specify
the states entering block 16 and omitting other attention outputs'
history dependence.
