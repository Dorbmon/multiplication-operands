# Does block 14 transmit the operation in a parenthesized expression?

## Motivation

In Qwen2.5-0.5B we replaced the whole inner expression by a donor
after block 14. In the ARRIVAL screen the edit then worked in both
directions with a multiplication donor on 76 of 186 cases. With an
addition donor it worked in both directions only three times. We
also saw the single-head results for block 14. Leaving out head 7,
13 or 5 reduced the count of four simultaneous successes the most
when the later blocks retained the alternative inner expression.
This motivates the following exploratory test. We have seen these
earlier results. This is a new comparison specified before inspecting
its interventions. Arithmetic inputs repeat across comparisons.

## Four ordinary equations

Consider (3*4)+5 and (7+5)+5. Both yield 17. Using the other operation
with the same arguments gives 12 and 40. Keeping the operation but
taking the other arguments gives 40 and 12. Transplanting an evaluated
subtotal or copying the donor answer still predicts 17. Score both
directions jointly for every comparison and use greedy decoding of
the two decimal digits and newline.

Exhaust e,f,u,v in 2 through 9 and g in 1 through 9 such that
ef = u+v, e and u differ, f and v differ, and

    10 <= e+f+g < ef+g < uv+g < 100.

Use all 520 sets (69 distinct argument quadruples), and those in
which both originals and the two literal recombinations are correct.
Report the subset with three distinct first digits. Retain the
demonstrations, format and common outer digit throughout. Treat
repeated triples as dependent. Also report the 324 five-tuples not
among the matched donor pairs in ARRIVAL. Their component equations
and combinations of arguments can have been seen before.

## Intervention sites and primary comparison

I includes the inner expression through the punctuation before the
outer digit R. O is the operator within the parentheses. Evaluate
these predictions in order.

* Swap I permanently at each boundary. The block 14 hypothesis
  predicts an interval after the operation has been read but before
  both arguments have been read. A swap in this interval should
  retain the operation and change the arguments. The primary boundary
  is just after attention and the MLP in block 14, before block 15.
* Give block 14 the alternative I but restore the original I for all
  subsequent blocks. The alternative I can affect the model only by
  how the queries from R onward use its keys and values at block 14.
  This should change the operation. Together with a permanent swap
  beginning at block 15 it should reproduce a permanent swap beginning
  at block 14, with no change to the final answer where the two
  operations and sets of arguments agree.
* Use only O in the temporary swap. This token has not seen the
  second inner digit. For the primary test count sets where this
  changes the operation, the late swap changes the arguments, and
  the two together give the original answers, in both directions.
  Also report the full temporary I instead of O in this test.
  Neither of these results would prove that the model cannot use
  a subtotal elsewhere. The new test is about which information
  can be transferred separately.

## Competing explanations and controls

Test all 16 subsets of four changed positions (first digit, operator,
second digit, closing punctuation) at block 14 with restoration. Test
the operator value alone and key alone. Include both as an identity
check against swapping the residual at the operator. Feed in the operator
from an isolated prefix ending at O with either the old or new first
digit and either the old or new operator. This excludes both the second
digit and the outer addition from the operator source. For the complete
temporary operator swap restore all but each single head or restore
each single head in turn, at queries from R onward. Include heads
5, 7 and 13 jointly and their complement, and split the same change by
query (outer digit, equals sign, generated digits). These are entire
changes in head outputs, which can include changes of attention weights
on other positions. Compare to the value-only effect. No head is
selected using these results.

Check ordinary and zero changes, reconstruction of the complete
swap from the temporary and permanent operations, and consistency
of the control prompts under the same batch layout. Keep signed
differences within arithmetic sets and resample argument quadruples
as a sensitivity analysis.
