# Does a signal written at the equals sign get read out later?

The new equal-first-digit panel in the series study gave 73 correct
answers supplying R in block 16, 12 supplying E in block 22, and 256
using both. We now test the specific connection in Qwen2.5-0.5B. At later
queries only, change R through H7 and H8 in block 16, and E through H4, H6
and H0 in block 22. The latter three were selected independently by the
original late attention study and the new E-value development test. Leave
the prompt completely alone. Include all-head key/value and value-only
controls. Require the three freely generated digits plus newline and
equations with two correct endpoints. Evaluate the same 300 contrasts in
the older library and report the new denominator.

Predict the state at E just before block 22 using only the ordinary
recipient run, a label-indexed development code for d and the MLP deltas
of the previously selected leading-digit graph. Add all inferred writes
to the base state at E because the intervening operations have residual
skips. Project this state through the original normalization and value
projection. Compare with using just M20 after H7,H8 and dropping M20,
or either head, in the reconstruction. Examine keys separately. Compare
the change at E with the actual output difference in M20 on two ordinary
equations and the effect of omitting it. These analyses were designed
after discovering the joint effect and are exploratory.

Also examine what the late read conveys. Reuse the four-way paired
high-term/carry cases from the separate subspace study. A single tens
query sees the clean prefix. Copy E through the identified heads or all
heads at block 22. Compare the implied high-term, carry, donor and original
tens digit. A first digit shared by both endpoints does not distinguish
these hypotheses. Do not tune any intervention on this panel.

## Restrict the entire continuation

On 268 eligible same-first-digit contrasts in the cached layout, a
recipient-conditioned estimate of the state at E supplied the keys and
values for 255 correct completions (three heads for values, all for keys).
The M21 difference alone supplied most of the value effect in a separate
test. Downstream computation was free. We now restrict the entire change
to H7,H8 at 16, M16 through M23, and three heads at 22. Restore *every*
other attention output after 16 at all queries to that of an ordinary
recipient run with the same token history. In the three heads, let only
the key and value of E change. Restore their queries, all other keys and
values, and their entire attention output in the prompt.

Test the same cases as the earlier 2,510 contrasts. This includes
contrasts on which the leading digit changes. Ask whether allowing just
the M21 change into the E memory, or omitting it, suffices. Isolate the
effect of M20 on the M21 response. Evaluate single-head losses, MLP
losses, the direct triad, the three-head unrestricted attention variant,
and the identity. These are tests of changing some model computations on
top of recipient activations. They do not attempt a faithfulness claim
for every normal calculation.

## Is H8 simply making the H7 intervention larger?

H7 and H8 share the value mapping, while the 2,204 eligible contrasts
gave 1,535 correct transfers with H7, three with H8 and 2,048 with both.
The improvement could be a change in the size of the residual edit.
Use the original cached layout with the same donor and compare the two
projected displacements at each query. Enlarge H7 or H8 alone to the
norm of their sum. Also project their sum onto each individual direction,
swap attention coefficients, and use the other five output projections
of this key-value group in place of H8. Keep H7 fixed, match the size
of H8's contribution and then match the complete edit size in the last
control. Compare reversing H8 or giving it another right digit with H7
unchanged. Use the first query before any model-generated digits for
descriptive geometry.

Also separate H8 by query, while letting H7 read the target at every
step, and repeat with the roles interchanged. Record the leading
digit and the first two digits in addition to the entire product. All
counterfactuals use their own generated tokens. The development and
outcome counts of this study are already known. The goal is explanation
of this particular paired effect.

## Can one head substitute for the pair?

Assigning the sum of the H7 and H8 right attention weights to the H7
change alone produced 2,037 exact hits. In contrast, matching the residual
norm of the joint edit on H7 gave 1,629. The projected displacements often
oppose one another. The sum rule uses H8's own attention pattern and can
exceed one. This motivates an explicit test of raising H7's write.

Use the development grid to choose one multiplier on H7's original
attention weight and one constant replacing that weight, in either case
applied only to the right-value difference. Evaluate 0.75 to 2 inclusive
in steps of 0.05. Choose by exact hits on eligible cases, then distance
to one and then smaller value. Test on the same original evaluation grid,
including controls with the effective weight capped at one, matched and
mismatched source digits, and compare with a different example prefix.
A constant over one cannot represent a softmax attention probability.
This is a change of output, with no attempt to make a new attention row.

An enlarged change could just overwhelm inconsistent information which
remains at H8. Replace both heads' right values with a common development
mean. Reintroduce the proposed value only via H7, with and without the
selected gain. Measure clean computation from the 539 held-out equations
and substitution over the original grid. Remove H7 and H8 contributions
separately as well. Read H8's attention to the units and right position
on the clean computation. For these diagnostics estimate the common value
from the 29 development left inputs at multipliers 1 to 9. Unlike ordinary
substitution, centering one source is an intervention off the natural grid.

## Applying the same gain inside the restricted computation

On the natural substitutions, the development scalar of 1.55 gave 2,042
hits with H7 versus 2,048 with the two heads, despite differing outcomes
on 162 cases. Centering H8 at R made H7 much stronger. Check whether
this survives the restricted computation, whose deletion of H8 cost
533 products. In this follow-up supply the *mean* digit, without taking
any activations from the alternative equation. Use the same edited and
reference branches as the bounded test. Compare the actual H7 read,
the gain, the constant, the capped gain and a centered H8, with both
prefixes. Can we allow no other edited head in block 16, and still
recover most of the joint result? Does the amplified read still require
M20 and the later read? Keep the original choices. Score against the
same clean controls as the bounded test. Distinguish deletion of an edit
in H8, which leaves the old signal, from taking that signal away.

## Before the block 16 read

The multiplier means and H7 gain work well even though using an isolated
token as a value source works poorly. Determine how much computation
is required to construct this *input* to the local circuit. Change the
embedding in a fixed background. Use a single average of each of the
first 16 attention writes at R over the 29 development left inputs and
nine multipliers. At each MLP either use its single average write, or
recompute the response, including its norm, from the evolving residual.
No attention, context token or digit-specific write is available before
block 16 apart from the original digit embedding. Apply the native
block 16 normalization and shared value projection. Compare with the
nine development mean values in the H7 group.

Score all 65,536 MLP subsets by total squared deviation divided by
the squared variation of the nine reference values around their grand
mean. Keep the best per size by that score alone. Choose the smallest
whose relative squared error is at most 0.10. If none qualifies take
the least error. Break remaining ties by smaller bit mask. No product
labels or logits enter this search. Use this rule before inspecting
the new computations. Compare the resulting value tables, the
complement, and versions removing the raw embedding's final skip,
on the synchronized whole-product test with ordinary H7 and H8 at
every query. Also evaluate the chosen circuit with the bounded late read
and with gain on H7 alone. Check both prefixes without refitting.

To test deletion in a network with live attention, also construct
development value tables in ordinary forward passes, replacing the R
output of just the omitted MLPs by the matching global means. Average
these codes over the development left inputs. Compare keeping only
the selected MLPs with holding just these MLPs fixed. These are
interventions on the source table only. They do not measure the
end-to-end effect of deleting an MLP in the recipient.

## Is M0 important in an ordinary forward pass?

All 5,064 subsets meeting the early fit criterion include M0. Does
M0 still matter outside the synthetic construction? In a normal n*b
forward pass write the M0 output at R from n*d, leaving the original
digit, the M0 input and the attention outputs untouched. Compare a
change to A0 alone, changing the input to M0 from either the raw digit
or attention alone, and copying an M0 write from a prompt consisting
solely of a single digit. A second comparison uses the native M0 weights
on the embedding alone with no attention, or with the single development
attention mean. Also run n*d with M0 restored from n*b. Scores are
always relative to n*d for consistency. This last condition starts
from the alternative on purpose.

Test whether the transfer follows the proposed edge. In the edited run
restore only H7, only H8, both or all block 16 reads of R to the original
value. Conversely, take the new block 16 value from the M0 edit, with
all intervening responses intact, and transfer only that value to H7
and H8 in a separate unmodified recipient. Test the direct residual skip
by adding the difference in M0 writes to the original stream just before
the block 16 normalization, without intervening responses. For a
complementary test subtract that difference from the actual altered
stream. Change only the two value contributions in both tests. Repeat
with the second prefix and a second precision when feasible. Report
paired eligibility and greedy whole products, plus the alternate
digit's value geometry. No answer labels are used in these edits.

## Is M0 a general digit input?

Supplying the first MLP's write evaluated at a digit embedding alone
gave 2,166 products on 2,204 eligible changes. This could be a property
of token identity with little relation to the role of a multiplier.
Change the digits of both operands on constant prompts. No digit-specific
hidden states are obtained from equations. Evaluate the same map from
the ten vocabulary embeddings through M0 (including its input norm,
no attention) in two-digit by one-digit multiplication, addition and
subtraction. Include a longer left or a longer right multiplicand in
two further multiplication tests. Use worked demonstrations matching
the task and the same 539 test indices as in the fixed-input study,
with an extra units digit chosen once per expanded operand by a seeded
draw. Use the same two backgrounds, expanded to the proper length.
Score every product/sum/difference, also measuring agreement with an
ordinary run and preservation of the answers it got right. With weak
clean performance these measure different properties.

In a constant prompt replace M0's output at every input digit in the
query with the context-free write for the requested digit. Compare adding
its change relative to the prompt digit instead, and evaluating M0
after adding the existing attention output in the constant prompt.
As controls supply the wrong digit (shift by 3 modulo 10) or leave
the inputs unchanged. Check that a self-write has no effect.

For multiplication on the original 539 equations, restrict the
substitution to particular channels at the input of M0's down projection.
Rank channels by the sum of squared changes about their digit mean times
the squared norm of the corresponding projection column. Select the
shortest prefix of this order whose omitted centered contributions have
total squared norm below 10 percent of the total centered write variance.
This criterion uses the ten embeddings and weights only. Test the
complement, five equally sized random sets and a range of fixed sizes.
Report whether the choice promotes correct answers on both backgrounds.

## Separating digit identity from the role of a multiplier

When all digits were supplied at M0, the unconditioned map gave 248
and 254 products. Keeping the fixed prompt's first attention write at
each position raised the counts to 483 and 509. This may require a
position-specific vector or merely a common offset. The value projection
of Qwen2.5 has a bias. Because attention weights sum to one, the
contribution of this bias to the output projection is a constant. Test
the actual projected bias as the offset at every position. Also use
the last-position attention write from the single fixed string "Digit: 0",
and the average over the three input digits of the constant "24*5="
with our worked examples. Try the individual writes from its three
positions as global constants as well. Compare a sign reversal and
three coordinate permutations of the neutral offset, plus removal
of the value bias from the attention write. Generate all five tasks
again. These vectors are selected without answer fitting. Use the same
offset across input positions and operations except for the local control.

Independently, keep the left operand and change the multiplier (or
corresponding right digit in addition and subtraction) on the same 2,510
test contrasts with solved examples for the current operator. Compare
a single write at M0 with the value contribution at every individual
layer and the two multiplier heads at block 16. Clamp those reads
during the M0 change as before. Use both the current task's value
and a fixed table of mean values from multiplication. Compare the
operators also on the intersection of eligible cases. There is no
assumption that equal task length gives equal attention patterns.

## Do the two read heads exchange roles?

The matched operator comparison on 2,510 test triples showed a strong
reversal between multiplication and addition. Test whether swapping
attention coefficients between H7 and H8 can reverse their roles
within an operator. These heads share one value, so the contribution
to the residual before rounding has the form a_h W_h (v'-v). Cross
the source of a and W. Also rescale the latter to equal the former's
natural projected change norm on each example. Compare unit coefficients
and a common output norm (6, close to the previous effect size of H7).
Compute these changes online on the edited history. Include an independent
mean table from multiplication development examples, no change and an
ordinary pair. Report complete answers, attention at E and later clean
predictions before the newline. Recheck that all native controls reproduce
the original IDs. Since demonstration content and length differed among
operators in the first comparison, repeat after holding the entire prefix
fixed. Use one example of each operator with a development tens digit.
The product length and difficulty can still differ across operators.
Show results also on the common eligible triples. This is an exploratory
cross-task comparison.

Require equal answer lengths on both sides and across operators as a
control. Under the mixed prefix use all 186 directed cases with two-digit
products, sums and differences on the six held-out tens. Also use all 224
with three-digit products and sums, since a three-digit difference is
impossible. Report transfer among cases solved by all the operators
under comparison. These panels are separate controls on the interpretation
of the role switch. They overlap previously seen equations. Changes to
the first differing digit and carry structure can still vary.
