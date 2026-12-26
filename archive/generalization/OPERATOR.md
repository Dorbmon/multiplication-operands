# Can one direction at the equals sign switch the operation?

## Motivation

At the entrance to block 13 in Qwen3.5-0.8B, the inner term I alone
can be exchanged in both directions with a product donor in 114 of
186 triples but with a sum donor in none. Also exchanging the equals
position E raises these counts to 124 and 88. With the addition donor
we subsequently checked whether taking arguments from I, operation
from E, and final addend from R would explain the replies. This works
in both directions on 13 triples for the I edit but on only one triple
for the E edit. We therefore ask whether more local interventions at
E can switch the operation while preserving the arguments. We have
also seen the Qwen2.5 operation and independent subtotal results,
and the earlier depth scans. The contrasts below were chosen before
examining activations or outputs in this new comparison.

## Test equations

Keep two arguments a,b fixed. The questions (a*b)+c and (a+b)+c
have different digits in both answer positions. Use digits 2 through
9 inside the parentheses, 1 through 9 outside. For the same receiver
select two different subtotals q. For each, take a product and a sum
with disjoint argument sets, both also disjoint from a,b. Exclude
a pair if its sum equals its product. The donor answers q+h have
a different outer addend from c. Each is a two-digit number with
both digits different from those of either receiver answer. Also
require two-digit q+c different from both answers and exclude any
case where borrowing h alone, with or without changing operation,
can give either destination. The two q+h differ.

Take every unordered a,b and c admitting these comparisons. This gives
144 questions from 20 unordered pairs of arguments. Choose the
orientation of a,b and a pair of donor contexts by a fixed seed.
Run both directions in every case. Require the two digits and newline
by free greedy decoding. Give counts on all inputs, with the two
ordinary answers correct, and with all six ordinary answers correct.
The two directions and the two sources are repeated measures.

## Edits specified in advance

Only E is changed, at each of the following block entrances separately.
Qwen2.5 uses 14, 15, 16, 17. Qwen3.5 uses 12, 13, 14, 15, 16. Also test
the unchanged E embedding at entrance zero. Keep the full receiver
states elsewhere, including at the positions of the generated tokens.
Recompute both the edit and receiver on the actual generated prefix
at every step. The primary Qwen3.5 comparisons use 13, the entrance
immediately after the earlier disappearance, and 14 where the simple
operation pattern occurred more often. No new site is selected by the
outcomes on this panel.

* Supply the E state from each donor. Test whether it preserves the
  original answer for the same operation and gives the switched
  answer for the other operation. Also supply E from the actual
  switched receiver as an informed comparison.
* Let w be the mean over the two donor contexts of E(sum) minus
  E(product). Add w to the multiplication prompt, subtract it from the
  addition prompt. Compare w, its negative, and a matched difference
  between the two donor contexts averaged over their two operations.
* Make a fixed direction u in a separate batch. Use every ordered
  product and sum argument choice above with equal subtotal,
  disjoint arguments and outer digit zero. The 59 instances share
  eight subtotals. Average sum minus product differences within subtotal,
  then average the eight results equally. None uses a test outer digit.
  Give u by itself. Split w into its orthogonal projection on u and
  its remainder. Give each separately without scaling. The operation
  difference can include other correlated features of these prompts.
  A positive outcome is a test of transfer, not unique identification.

We check that all embedding-level edits preserve the receiver, as
does the identity at every depth. Include a separate reconstruction
by adding the projection and remainder in float32. Record any
prediction differences from adding the original w. Verify that
the operation assignment is unchanged in all controls, report the
numbers of full reciprocal switches and separate one-way hits, and
distinguish success for both sources from success for either one.
