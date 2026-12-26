# Can restoring the earlier computation rescue the units digit?

The first Qwen4 run of the [four-answer test](COLUMNS.md) gives
489 correct two-token prefixes in 588 requests when copying the
whole M32 write from the donor at the equals sign, but just 128
complete combinations. It gives the entire donor product 280 times.
This analysis was designed after seeing those results on the original
prefix and before we scored the fresh prefix. We also know the
[query results](QUERY.md) in Qwen2.5, including the output copy control.

## Questions

Could a useful change for predicting the tens interfere with the next
calculation? Compare two histories that have exactly the same text up to
and including the tens token and the same intervention through the
choice of that token. Change which hidden states can be read afterwards.
This tests a specific source of conflict. It cannot demonstrate that an
untreated network makes such a reset.

## Procedures

Use the same 147 groups, two donor equations, two settings of the read
and two demonstration sets. No target token enters generation. Recompute
the prefix at each query without using a persistent key/value cache,
putting the tokens actually generated into the earlier slots. Keep the
ordinary recipient and donor branches running on their own histories.
Use the two multiplier reads at 27 and 31 for setting d as before.

The main change is the entire M32 write from the donor question at
the equals sign E. Also test the input to expert 135 at E, the same
expert input at the hundreds position H and the entire M32 write
at H. At H take the donor activation under its own first token.
Use each of these four changes only starting with the prediction of
the tens digit. In Keep, repeat the change on every remaining step.
In Reset, omit it after predicting the tens digit, recomputing all
positions with only the same multiplier intervention in place.
The first two tokens and digit scores at these predictions must
be identical between Keep and Reset. For reference, also apply the
two E changes beginning on the first prediction and continuing
throughout, as in the earlier work.

## Controls and comparisons

At H in a separate control copy the donor's final hidden state only
when choosing the tens. Its distribution must reproduce the donor's
second prediction. It sends no other signal to later queries. For this
copy control and for Reset with the full E change, compare the usual
multiplier intervention from E onward with allowing it at the query
predicting the units alone, or at every query except that query.
Test all heads at 31 alone and the four heads at 27 alone at the units
query as well. These late-only contrasts must agree with the original
read setting through the first two predictions.

Count complete products through newline, correct prefixes, all four
answers in one group, returns to the donor, and gains versus losses.
Compare Reset minus Keep on the same requests whose two-token prefix
is correct, as well as over the whole set. The primary contrast uses
the entire M32 output at E with both multiplier reads. Resample whole
recipient left operands for descriptive uncertainty. Measure all
responses, then require the same five controls as before. Report
the two demonstration sets separately. Require all four answers in
both as a check on stability. These are exploratory interventions
on constructed outputs, distinct from a test for partial products.
