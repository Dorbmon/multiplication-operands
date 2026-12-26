# Which read supplies each side of the multiplication inside M20?

We have seen the results of SOURCES.md. In particular removing the
local gate times up cross term in M20 nearly duplicates the loss from
removing its entire local interaction. This does not identify which
reads provide the left and right changes to these channels. Here we
vary the actual suppliers of those two changes on the same inputs.
This study is exploratory. We use no selection on answer counts.

## The comparison

Use the float32 implementation, two test sets and all previous checks.
The left changes can enter through H11 at T and U, H10 at U and H8
at T and U. The right changes can enter through H7 and H8 at R.
For each of all 32 subsets allow only that set of reads to take the
new entries, through all four prediction steps. Record every prediction.
When the same head has two sources it always uses a single softmax.

At the equals sign, in runs changing just one operand, record the
gate and up responses at M20. Form C(S,T) from these measurements
as in the paper, where S is a set of left heads and T a set of right
heads. Each C uses two separate runs on the base prompt, with no contact
between the two new inputs before the channel products. The full term
uses all three left heads and both right heads. For each nonempty
choice on both sides compare the following.

1. Replace the full C in the joint seven-read run by C(S,T). This changes
   only one write in M20, at the equals sign. Intervening layers and the
   rest of the computation may already encode both changed operands.
   Also replace after scaling to the norm of the full C.
2. Remove every local source in the earlier study up to and including
   M20. Fix M20 to its additive write plus C(S,T). No joint input can
   affect M20 through the earlier interaction terms here. Later blocks
   respond freely. All seven reads still contribute to the additive
   information about the inputs and to later prediction steps.
3. Use only C(S,T) as the local source at every MLP from M16 to M23,
   with the two attention sources off. The response to previous
   interactions in each MLP remains live. Compare the full C to the
   earlier just-cross result.

In all three comparisons after the equals sign use the seven reads,
full-vocabulary choices from the model's actual generated history and
the usual terminating newline. Check unmodified, additive and full
conditions against their matched runs. Distinguish the counts from
changing only the listed heads throughout and changing only the
supplier of an interaction in an otherwise larger computation.

## Controls

Test the gate from one side and the up projection from the other in
each direction. Compare direct head changes at M20 without intervening
responses, with and without norm matching. In the two main settings
test just H8 on the left and H7 on the right. Include the reversed
sign and a length-matched term from the next row of the batch (cyclic).
Run these controls for all seven reads as well. Calculate cosine and
relative norm of the candidate cross writes with respect to the full
term. Use the earlier two ordinary eligibility filters and resample
original left operands for contrasts. These tests do not assign each
unit a unique function or assume that one subset alone should suffice.
