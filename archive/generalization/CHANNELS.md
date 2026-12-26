# Crossing the inner expression and equals sign

## A follow-up to the bidirectional exchanges

In Qwen3.5-0.8B, immediately after block 12, neither the inner expression
through the closing punctuation (I) nor the equals sign (E) transfers
the subtotal by itself on all four tests of a single triple. Moving both
together works on 69 of 186, including 41 of 73 with correct controls.
Among the 39 with correct controls and different requested leading
digits, the first token already separates the edits. I alone gives all
four first tokens once, E alone zero times, and both together 33 times.
We have seen those results. This follow-up defines new assignments of
old digits and terms before inspecting these new interventions.

## Predictions with distinct digits

Choose p < q and an addend c so that A = p + c and B = q + c have
two digits and differ at both positions. For each subtotal use one
product and one sum with disjoint argument sets. Call their prompt
states M and S. For each candidate, each inner expression ends with a
second addend h different from c. Require p + h and q + h to have the
same first digit and neither to have the units digit of either A or B.
Of the possible inner values 8, 9, 10, 12, 14, 15, 16 and 18, none ends
in 1 or 3. Therefore using (7*9)+c or (9*9)+c as the receiver cannot
supply either desired units digit by copying its correct answer.

Use every qualifying tuple from digits 2 through 9 for the inner
operations and 1 through 9 for the outer addends. Exclude any pair of
inner arguments that gives the same result under the other operation.
Use one reproducible choice of expression per operation and subtotal.
There are 264 tuples, 92 different (p,q,c) and 24 different pairs (p,q).
They are dependent comparisons.

## Interventions

Use the same two examples as the bidirectional exchanges. At one
boundary retain R, the last addend, and all generated positions D from
the receiver, recomputed on this branch's generated history. Supply
I and E independently from four sources Mp, Mq, Sp, Sq or leave
either as in the receiver. The 25 choices include the identity and both
single-position controls. The other receiver is tested separately.
No source for the edit contains one of the four literal recombinations
with c. Run those as separate controls. Do this in Qwen3.5-0.8B at
entrance 12, 13, 15 and 16, and in Qwen2.5-0.5B at 14, 15, 16 and 17.
Test the embedding boundary too. Verify that E has no effect there
and all literal recombinations reproduce their controls. Verify ordinary
answers and unchanged scores at every depth on both receivers.

At each boundary and for each choice of operations (M,M), (M,S),
(S,M), (S,S), give I and E the two different subtotals in all four
combinations. In the two matched cases require A and B respectively.
For the other two cases, test four incompatible predictions.

* I supplies both digits of its sum with c.
* E supplies both digits of its sum with c.
* I determines the tens digit and E the units digit.
* E determines the tens digit and I the units digit.

Require the whole four-answer pattern including newlines under
full-vocabulary greedy decoding. Score the leading digits separately.
Record cases that succeed for all four operation choices, and for
both receiver choices. Give unfiltered results. Also check the subset
with all ten ordinary prompts correct, including the four unedited
target recombinations. Check transfer with I or E changed alone.
The central comparison is at entrance 13 of Qwen3.5-0.8B. The other
sites test how the behavior evolves across the prior transitions.
A mixed pattern concerns dependence of answer digits. It could arise
from computing the subtotal more than once. A failed pattern leaves
open other joint or conditional uses of these positions.

## Additional subset

The first Qwen2.5 run left only four cases with all ten controls
correct. After observing this, we added the Targets subset for both
models. It conditions only on the four unedited recombinations using
the desired outer addend. Retain the original All and Strict panels.
