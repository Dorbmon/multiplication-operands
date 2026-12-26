# Cross-series mechanism test

This internal design follows the Qwen2.5-0.5B mechanism study and the earlier 20-recipient chat study. We verified the tokenizer positions and tried six formatting examples in Qwen3.5-0.8B. This study uses new interventions in additional checkpoints. It keeps the arithmetic task fixed. It does not assume layer numbers or head roles are shared across models.

## Inputs and scoring

Use the same literal two demonstrations and plain equation completion as in the mechanism study, regardless of the instruction tuning of each checkpoint. Work over 10 to 99 times 1 to 9. Require both products to be three digits and their first digits to differ. Omit either worked example as a fact. Partition by left tens (development 2, 5, 8, test the other six). Draw up to two directed contrasts per development left operand and up to four per test left operand without replacement using seed 20261212. No intervention outcomes enter the draw. Report all cases and counts where both endpoints are clean-correct. Each model faces the same prompts, including when these omit the model's usual assistant preamble.

Use a causal prefix check of exact match. Supply a candidate's three answer tokens after the equals sign. Compute the model's full-vocabulary argmax at the equals sign and at each of the three supplied digits. Require the three answer digits and newline in order. A failure at any position is a miss. By causality this tests the greedy path to one exact answer. Predictions after a divergence have no interpretation as the model's freely generated continuation. Validate agreement across two supplied suffixes at the equals query, check identities and compare with free decoding. Use first-digit accuracy and the margin between target and original first digits as separate diagnostics.

## Interventions chosen before the additional layer scans

For each block, supply the pre-block residual at the right operand R from n*d in the n*b run. Also replace it temporarily, restoring the old R immediately after the block. This includes recurrent and full-attention blocks. Compare with changing just the value read from R, including post-convolution values for gated delta networks. In full attention the rotation, query, key, recipient gates and any sparse attention pattern remain intact. In a delta network this is a change to the value at one recurrent update that can propagate to later times. It has a different interpretation from a single softmax edge. Revert changes to R itself. Allow changes to propagate to the equals sign and the subsequent answer queries.

Identify the largest fall in exact success between adjacent persistent R sites, preferring the earliest in a tie. For the temporary value change choose a block by development exact success, then development mean first-digit margin, then earlier depth. Sweep its individual heads and rank with the same tie break. Freeze the head choices before testing. Compare the best single head, the top pair, the complement, all heads, and prompt-only versus later reads on the test split. Include the strongest full-attention block separately if the overall choice is recurrent. Test the suffix-cache rescue around the identified break. If no single site suffices, compare interventions addressing multiple blocks. Keep first-digit and full-integer tests distinct. The auxiliary checks and later follow-ups are exploratory and are reported as such.

The raw, unprefixed Gemma 4 format failed the ten-prompt implementation check. The native tokenizer specifies token 2 (BOS). We insert this token for Gemma 4 and retain identical visible text and the unprefixed Qwen inputs. The validation prompts are for implementation checks and were seen before development selection.

## A specific depth prediction, after the first two new development scans

In Qwen2.5 the motivating pair was block 16 and MLP 20. The development scans on Qwen3.5-0.8B and Qwen3.5-4B selected block 15 with MLP 19 and block 19 with MLP 23, respectively. This suggests the specific prediction that the receiver selected by the same criterion will be four blocks after the strongest read. Record this here before seeing the head/receiver results on Gemma 4, Qwen3.5-9B-Base or Qwen4. For the DeltaNet hybrids this offset is also the next full attention block, so architecture and relative depth cannot be separated in those checkpoints. We will report failures. This is an internal exploratory record.

## Matched batches and direct decoding

Early development on the 0.8B model showed two changes of argmax after the forced trajectory had already diverged under an identity edit. We therefore fixed simultaneous batch size within a scan and match each set of edits to an unedited forward of the same shape. Rerunning development left the selected block unchanged. For the primary test comparisons repeat the interventions under ordinary greedy generation from an unfinished prompt with no candidate suffix. Re-evaluate the full history at each step. Use a reference row on the same generated tokens for every intervention that needs untouched heads or MLP responses. Compare the independently implemented outputs with the candidate-prefix check.

## Additional checks on the selected sites

Reuse the 606 crossed donor tuples selected in the original case study and reassess all four clean answers in each checkpoint. Evaluate the same two opposed predictions on the first digit, using the development-selected heads, all heads, and the MLP with the largest observed interruption. The panel was filtered on the original model when selecting donors. This experiment tests the role of the chosen sites, separate from exact full-integer recovery.

Also revisit the original 160 paired recipients. Compute suffix differences from isolated multiplication facts immediately before and after the natural transition. Deliver the pre-block difference a block late. Restore the clean value read under the original intervention or supply the early edited value during delayed delivery. The strongest full-attention read is chosen for this test. Retain all cases, score when the donor facts, isolated local fact and recipient are clean-correct, and require both members of a pair. These measurements use the new plain-equation format and model-specific beginning-of-sequence token. They are distinct from the earlier chat observations.

## Recombining two operands at the selected block

This is a follow-up after the initial Qwen2.5, Qwen3.5 and Gemma 4 scans and the opposed first-digit tests in the smaller Qwen models. Sample 200 rectangles of multiplicands n,m and multipliers b,d. Require left tens in the evaluation set, changed left tens and units, and three-digit products nb, mb, nd, md. Each decimal column must have four distinct digits across the four products. Exclude the demonstrations. There are 1,118 unordered rectangles. Seed a draw without replacement and balance the four choices of starting corner. No model output enters selection.

Start with n*b. Supply values from the left positions in m*b and the right position in n*d at one development-selected softmax attention site. No edit uses the m*d computation as input. Restore all queries before the equals sign. Decode from an unfinished prompt. A successful joint prediction of md has a different digit in every position from both sources and the recipient. Require each of the four clean equations to be solved within the evaluation batch. Retain unfiltered counts. Compare left, right, simultaneous and a version restricted to the two selected heads on the right. Use the receiver selected on earlier one-input development cases. At this MLP compare keeping the original write, supplying the joint write alone in a reference computation, and substituting the sum of the two individual responses minus baseline. Also match the norm of the joint change in a separate arm. In every such test all comparison branches receive the same generated history as the evaluated branch.

The value edits supply contextual activations. The right value in n*d may carry information about n. A success tests recombination under this specific intervention. Any effect of additive substitution is a dependency on a joint response at that location, including changes computed upstream. It cannot on its own localize the first interaction.

## Interactions inherited by an MLP and interactions formed at it

The additive output substitution gave three recombinations in the free Qwen2.5 rectangle test. This cannot distinguish an MLP transmitting an earlier joint signal from computing one locally. Compare fixing the output interaction with presenting the same MLP with an additive input, leaving its residual skip untouched. We define a telescoping decomposition, including the normalization in the MLP. Use B, L, R, J for baseline, left, right, joint, and use + as shorthand for L+R−B. At the MLP input x, let z be RMSNorm(x). Let f(z) be the MLP, g(z) and v(z) the activated gate and the up projection. The following are candidate writes.

1. Output sum O = f(zL)+f(zR)−f(zB).
2. C = O plus the two cross products of the separate gate and up changes through the down projection.
3. G = f(zL+zR−zB).
4. N = f(RMSNorm(xL+xR−xB)).
5. J = f(zJ).

In exact arithmetic C−O is a gate-times-up interaction, G−C adds gate curvature, N−G includes normalization, and J−N is sensitivity to the interaction already present at the input. The split is conditional on this order. For each MLP from the read onwards, intervene with O, C, N and the joint write with each increment subtracted. Use the identical unmodified residual skip. A comparison passing J−(N−O) preserves the difference attributable to the actual joint input while subtracting the response formed on additive inputs. Use a causal candidate-prefix check with the full-vocabulary argmax and compare unmodified, joint and additive cases with free generation.

## Controls on gate-times-up terms

After seeing the initial decomposition in Qwen2.5 and Qwen3.5-0.8B, repeat each site with the cross product removed, the two directions removed separately and the cross product removed while matching the size of the MLP change. For perturbation controls match the norm of the cross product separately in each case and answer position. Test random signs on the channel contributions before down projection, the cross product of another example in the batch, and an isotropic perturbation. The other-example condition cycles the rows inside a batch. Its later queries can depend on that other example's supplied suffix. Treat this condition as a controlled trajectory diagnostic. Measure the cosine between the cross-product write and the contrast between the two diagonals in the four-digit readout, with the final normalization gain included. The first digit is the cleanest test of this statistic because the prefix gives no information about the product. This measurement uses labels for scoring only.

## Three natural equations, no intervention

The leading-digit contrast was positive in all eligible rectangles in the Qwen2.5 block 20 and Qwen3.5-0.8B block 17 analyses. Freeze these sites. A contrast could reflect only suppression of donor digits or an effect of the value interventions. Therefore extract post-activation gates and up-projection outputs from ordinary text using each equation independently. Use all four orientations of every qualifying rectangle (4,472 directional contrasts). Test the same leading-digit diagonal sign with no joint input needed in its formula. Score separately the 918 rectangles outside the first 200. No clean filter here. Also predict the fourth digit by multiplying the extracted gate sums and up sums, versus adding the three projected MLP outputs. Restrict this diagnostic to the ten digit rows of the readout with its final gain. It is not greedy decoding.

A stronger diagnostic avoids selecting four-outcome rectangles. For the leading digit, use left inputs outside development. Average each gate and each up-projection over all other multipliers on that left number and over development left numbers with the right multiplier. Subtract the development-by-other-multiplier mean. Thus the reconstructed components for n*d never use an activation from n*d. For the third slot use a single fixed prefix of answer digits 1,2 for every equation, independent of the operands, and group left operands by units. Exclude the requested pair of units and multiplier from the entire reconstruction. Compare the prediction of multiplication modulo ten with an additive reconstruction and the MLP's own digit preference. Keep the averaged and three-corner checks distinct from edited computations.

## Is the right-read site also the left-read site?

On the original all-column rectangle test Qwen3.5-4B obtained the new right-only answer in 188 cases, the left-only answer in 77 and the joint answer in 73 of 200. We now explore whether other layers supply the missing left information. Keep the original softmax right-read site fixed. Draw 64 of the 335 distinct unordered development rectangles from the three development tens. Use single-layer substitutions of the two left values at each block with the right value supplied at its original site. Also supply the two left values at both the right-read site and one other site. Restrict outgoing effects to the equals sign and later positions. Test the two left positions separately as well. Report the additional layer with most joint integer hits on clean development rectangles, breaking ties by earlier depth. Test that choice on the 200 rectangles previously used, including a separate intervention changing the keys at the main site. Treat this test as an exploratory reuse of the same inputs.

## Independent inputs and right-value subspaces across releases

The two-operand value swaps use the left positions of m*b and the right
position in n*d. A right value could depend on n. A units value could
depend on the left tens. We will eliminate both dependencies using separate
tables. Reuse the 200 rectangles and the selected full-attention site.
Average right values at each multiplier over the 29 development numbers
(excluding 23), average units values separately over development prefixes
for each units digit and take tens values from prefixes at that digit. No
test equation is needed to look up the three inputs. Also test the right
table with the two unaveraged left values, and the left table with the
unaveraged right value. Leave attention scores and recipient queries fixed
at this operation. A separate arm changes the two left keys as well as the
three values, for comparison.

For the right-only condition test the centered rank-eight span of the nine
right prototypes, its complement and three norm-matched random subspaces.
Concatenate key-value groups before projecting. Compare both target hits
and preservation with ordinary greedy generation. Include a different left
source with the same right digit. This follow-up uses frozen sites and
reuses the rectangles. It is exploratory.

## Testing the second read, before additional free generations

On the original Qwen3.5-4B rectangle scan, the additional site selected on
development inputs was 23. This is also the MLP site from one-input
development. Combining left reads at blocks 19 and 23 improved joint
recombination from 73 to 171 on the candidate check, with most of the gain
from reading units at 23. Supplying both sources at both sites yielded
200. We predict that the effect holds in free generation from the bare
prompt and on the 918 other rectangles with changed demonstrations. The
latter were previously used for single-equation readout diagnostics but
have never been tested for recombination under this pair of interventions.
We also predict a gain in Qwen3.5-9B-Base, whose independently identified
right read and MLP are at 19 and 23, before looking for its supporting
left reads. These are exploratory predictions, recorded internally.

The altered visible prompt is 29*3=87, 51*6=306, 82*9=738 on separate
lines. Draw one orientation per rectangle in a shuffled balanced cycle.
Require a correct free response with newline. Include individual and
simultaneous edits, the two sites separately, adding one source at a
time, two later sources together, and isolating later reads by query.
The target input is never used as a donor. We also test the nonlinearity
at MLP 23 after both value reads in a separate matched-history replay.

## What do the later queries read?

In Qwen4, on the 200 different-leading-digit test prompts with the supplied
target suffix, changing the R value at the equals sign gave 128 successes
versus 129 for all later queries together with the equals sign. Post-block
replacement of both prompt states gave 200. This differs from Qwen2.5.
We will test whether the next two digits depend on reading the equals
state, R, or both. Use every held-out pair with the *same* leading digit
and both trailing digits different, excluding worked examples as endpoints.
There are 208 directed contrasts on development left tens and 300 on other
tens. The common first digit ensures the later intervention needs to do
the work, even when the first token is held exactly at the base response.

Before each selected block, give the recipient the target's residual at R
or E or both. Restore the entire original prompt after each affected block.
Only the computed answer-query states can carry the edit onwards. Also swap
the value alone at E or R within a block, restoring the prompt in the same
way. Rank by clean-eligible exact hits, mean tens-digit target minus source
margin, then earlier depth. Compare all-block and single-block changes, with
the best full attention sites chosen on development. The experiment assumes
no identically numbered component across architectures. The state operation
can include cross-position processing within a block. The value intervention
has a more specific interpretation in softmax attention.

## Does the mixed term matter on ordinary inputs?

The readout contrasts for three natural equations do not intervene on a
computation of the fourth equation. We will run the fourth equation
itself, in the absence of value edits, and manipulate only its MLP write.
Use the same prompt as the previous three-corner test, including the
full four-corner eligibility check. Withhold the fourth activation from
the formula for O and C. When predicting later digits keep the three
comparison branches on exactly the history of the target branch. Test
O, O+C, J-C, the local additive-input response and the norm and noise
controls. Also use the rank-nine span of the centered digit readout rows
with their final gain and matched random controls. The main comparisons
are O+C versus O and J-C versus J, both in unedited recipient equations.
The clean computation and all interventions are scored under the same
causal candidate test. Use 200 initial and 918 other rectangles in their
fixed orientations. The latter were already used to examine the
three-corner readout. They are neither independent draws nor new facts.

Use M20 in Qwen2.5 and M17 in Qwen3.5-0.8B, retaining M19 as a comparison.
Use the original one-operand receiver for 4B and 9B. At those same layers
also test whether MLP interaction is needed for the two-site interventions
in the larger two checkpoints. These probes were designed after seeing the
two-site intervention succeed on the first 200 in 4B. Free-decoding checks
will be reported separately. Cases with different activation targets
after a prefix error cannot establish free behavior beyond that error.

## Exchanging the mixed term between ordinary computations

Dropping the mixed term C from the MLP write in unedited Qwen2.5 equations
left only 83 of 694 eligible products in the additional rectangle sample.
A disruptive intervention alone cannot tell whether C directs the answer
toward a specific digit. Test a bidirectional exchange. Work at E only with
ordinary unsuffixed inputs. Match the leading digits of nb, mb and nd in
two rectangles a,b while changing the leading digit of md. Both m and d
must differ. Use a different rectangle c matching all four leading digits
of a with a distinct target equation. Select the corresponding control
for b. The panels include no model-based filtering. Sample up to five
pairs per distinct combination of observed triple and unordered target
classes. Use the remainder of the rectangle grid outside the original 200.

In the native computation of a's target, exchange C(a) for C(b), and
do the reciprocal exchange in b's target. C never uses its own missing
activation. Measure changes to the other target digit with full-vocabulary
greedy next-token prediction. Require each target's own correct leading
digit as the clean condition, and both directions for the paired result.
Control for digit-independent changes by using C(c) and by matching the
norm of the change. Compare a similar exchange of the additive part, the
full MLP write, deleting C, and the digit-readout projection and complement
of the change. Also report pairs clean-correct for all eight ordinary
equations. Use the frozen MLP sites from the earlier probes.

## From a mixed term to the digit readout

Qwen3.5-0.8B, M17. On the additional rectangles, O+C gave 815 exact
natural products against 56 with O. Removing the digit projection of C
left 914 intact, while removing its orthogonal complement left 125. In
the exchange study, C swaps in M17 got both leading digits in 116 pairs,
versus one in M19. Conversely the whole M19 write was more effective.
Test the hypothesized M17 to M19 connection directly. In Qwen2.5 test
M20 to M21, motivated by the late-read source reconstruction.

Use the same matched swaps, restore the destination response, or give
only that response to an ordinary target. Add just the source residual
change to an ordinary destination MLP input, removing it separately
from the changed one. Also project the destination response change on
the centered final readout and its complement. The primary comparison
uses both directions of each eligible pair. The selection uses existing
results and we make no claim of independent confirmation.

## Where is the Qwen4 effect distributed?

All 16 individual heads in block 27 got zero exact substitutions on 54
development prompts. The pair selected from margins gave 10 free substitutions
on the 200 test contrasts. The complete value substitution gave 133. Restoring
M32 removed every success. These results motivate two exploratory tests.
The earlier held-out completions and donors have already been inspected.

At the strongest block compare every nonempty subset within each key-value
group (two groups of eight), every pair across groups, the top-k prefixes
of the single-head order, and the complement of each single head. Use
this declared collection only. Select the smallest set retaining at least
90 percent of the exact successes of all heads on development. Rank
qualifying sets of this size by total hits, mean target margin and then
lexicographic order. Test the resulting set, its complement, both entire
groups and the original pair. Compare the best pair in this search to the
two best single heads. Test the equality query alone to check timing.
Also add a second value read to the primary one, comparing all 39 remaining
blocks on development. Select the best softmax block by the usual criteria
for free generation. Test that block alone and the joint change.

Test a competing account of the M32 role. The eight chosen expert IDs and
their normalized routing weights might change, the hidden state processed
by each expert might change, or the shared expert and its scalar gate might
change. Cross these three choices in all eight combinations. Use the
actual responses from a computation having block 27 value substitution
and an original computation on the same prefix. Restore the unedited M32
inputs or supply the edited inputs both on a clean and on a changed residual
background. Require exact agreement between the reconstructed write and a
direct swap when all three components come from the same reference.
Evaluate the leading digit, the complete integer and the behavior on
opposed donors. Use four-way and interaction tests to avoid treating a loss
under one clamp as conclusive evidence of a unique computational role.

## Can different reads supply different multipliers within a product?

The Qwen2.5 heads, the high-term and carry study and the two-site
Qwen3.5-4B result motivate a stronger question. Can different reads supply
the multiplier for 10a and the multiplier for u separately, for n=10a+u?
Keep n fixed and choose b,d so that nb, nd, 10ad+ub and 10ab+ud have four
different tens digits. Both products must be three digits. Also require
different units digits, and exclude worked endpoints. This rules out
success just by splicing any prefix of one answer with a suffix of the
other. There are 586 development contrasts and 1,048 evaluation contrasts,
of which 98 and 118 have the same hundreds token for all four numbers.
All results are exploratory. Many endpoints were used in earlier tests.

Use the two block 16 heads H7,H8 in Qwen2.5. For the larger dense Qwen3.5
models use all heads in the two full attention blocks 19,23 identified by
the previous studies, and use 15,19 for the smaller Qwen3.5. At the equals
sign and the query predicting tens, independently assign the original b or
new d value to each of the two reads. For the high-only answer 10ad+ub,
use b at the units query. For the low-only answer 10ab+ud, complement
every choice and use d at the units query. Leave the newline query alone.
Apply this to the contribution of the R position, with all other query
outputs retained before E. The clean d prompt supplies only the R value.

Rank the 16 assignments by the count of joint successes (both hybrids
on the same contrast) among clean endpoints on development, breaking
ties by the sum of the two individual hits, then by smaller mask integer.
If tied at zero this is still just an exploratory search. Use the candidate
test for selection and full free generation on the evaluation split. Show
the high, low and joint counts, whole new-answer control, and the schedule
switching both reads together before the units query. A separate report
will count those sharing a first digit. This procedure addresses a narrow
temporal and spatial division of labor. It cannot exclude an intermediate
computation in a different activation.

## Computing from tables without running either donor

Reading all three values at both 19 and 23 in Qwen3.5-4B produced 917
correct missing products on the 918 other rectangles. Its single error
came when changing 38*6 toward 79*9. On the 0.8B model averaging the units
value across development tens was much less effective than using the
whole left context. We now test whether the model can compute a full
integer from constant prompt tokens and an independent pair of inputs.
Use Qwen2.5 at its single read and the three Qwen3.5 checkpoints at the two
selected full attention sites. Record this design before the 9B tests.

Store the values at the left positions from prompts ending at each
two-digit input, with no multiplication sign, right operand or answer.
For each multiplier average the right value over the same development
left operands as before, truncating before the equals sign. Use the
stored values at every selected site and prediction query. Run the frozen
model on one constant prompt only, first 24*5= and separately 86*9=.
Restore query outputs before E and let other computations respond as usual.
These prompts and all table inputs retain our original two examples.
Only the two table indices change. No clean test equation runs in the
intervention pass. Run the ordinary model on the grid separately to
score a baseline. Count all 539 held-out equations (including two-digit
answers and excluding the demonstration), and the subset of 398 with
three-digit answers. Decode freely through newline, with at most four
tokens. Keep all inputs without any eligibility filter.

Compare the whole left table to a simple units mean over the three
development tens. To preserve information about tens without using the
chosen cell, also estimate the units value by the average over the nine
other units for that tens, plus the units mean over development tens minus
their background average over the nine other units. Compare changes at
each single site with joint changes. For clarity retain one-sided edits
and the count of targets correct for both choices of the background.
The grid has already been used in earlier diagnostic experiments.

## What information does the value at the units position carry?

The 0.8B fixed prompts solved 415 and 458 of 539 tasks using the two
left values. Averaging the units value over context reduced these
counts to 15 and 33. A causal explanation might be that later positions
read both left digits at U, or that even a local unit must match its
context. Test a substitution that distinguishes these outcomes.

Take n = 10a+u, m = 10c+w with both digits changed, fixing b. Select
a uniform sample of 200 unordered sets of four inputs sharing b with
two tens and two units from test digits. Require three-digit products,
four different answer tens, and no demonstration. Balance which corner
of the set is the recipient by cycling through four orientations in
sample order. Count exact matches to all of nb, (10c+u)b, (10a+w)b and
mb. Split out the subset with four correct native answers and report
unfiltered counts too. No selection by intervention result. These are
new contrasts among known inputs.

At every prediction query use the fixed-input sites for each model,
individually and together. Change T or U or both to the values of m.
Alternatively change U to the value from (10a+w) or (10c+u), varying
only units or only tens in its source. Cross each of those changes
with a change at T. At two sites also split changes, giving only T at one
site and only U at the other. Restoring outputs before E prevents those
queries responding to any edit. The values at T and U are causally
upstream of the multiplier. Check that T values are independent of U,
that the unedited trajectory survives self-replacement, and that every
intervention uses the recipient's input tokens. A U change that gives
mb despite the original T favors joint information at U. A U change
that gives (10a+w)b favors separable information. No change could also
reflect conflict with other inputs. Test Qwen2.5 and the three Qwen3.5
models. This follows inspection of the 0.8B fixed-input results.

## Expert implementation sensitivity

An early library-kernel sweep in Qwen4 produced 17 changes among 54
identity rows and nine among 54 self-value rows. Store those controls only.
All estimates use the subsequent fixed-tile implementation, in which
neither identity failed. Also rerun all 16 free conditions at the same
batch size, changing only the expert kernel. Freeze all sites and
head orders from the main study. Compute the exact counts on the common
eligible rows, and the number of binary and whole-token changes across
all 3,200 decisions. Do not select a kernel by these results. The exercise
compares two numerical procedures, independent of the comparison between
free decoding and checking a candidate answer.

## Where does the tens digit reach the units position?

In Qwen3.5-0.8B the units read at block 15 often transfers both left
digits. Reading U from the alternative tens with identical units gave
the new product in 180 of 200 cases. Changing only the T value did not
change any answer. Trace the calculation of the U value at this first
read. The quantity of interest is the change on replacing the tens
digit and holding the units digit fixed. Stop at U, before any operator,
multiplier or output token. At each preceding block supply the residual
at T from the base or alternative input. Every other position is free
to respond. Both references run unmodified in the same batch.

Use all 60 directed changes of development tens at fixed units, and
300 test changes of the six held-out tens, independently of b. Compare
each block alone, all except one and all blocks before each boundary.
Score by total squared error in the concatenated value at U, relative
to the sum of squared natural changes. Select a single block by least
development error with lower indices breaking ties. Compare the strongest
single-block effect to removal, and to cumulative transfer. Include
Qwen2.5-0.5B as a comparison. Report the size of the tens effects relative
to the total variation of the value. Repeat for the 4B and 9B models.
After identifying a candidate, test an internal cause and a transfer
of answers in the left-digit experiment. The primary site is fixed by
the earlier study. No answers enter the value metric or selection.

## Two routes through a recurrent block

Development traces in Qwen3.5-0.8B implicated blocks 1 and 0, both
gated delta blocks. Each has two ways of passing a change from T to
its neighbor U. The convolution producing query, key and value at U
can read projections from T. The recurrent update at T can also affect
U. The model has ordinary softmax blocks as well. Use a five-factor
intervention to separate these routes across all blocks before the
first selected read. Give the alternative tens state to any subset of
the three convolution inputs, the recurrent update at T, and the
softmax blocks. Counterbalance all 32 combinations. For each recurrent
block independently restore Q,K,V, decay and write gate at T just
before the recurrence. The T query itself has no later target in the
recurrence. The U activations of each branch are allowed to respond
throughout. Check the original and full endpoints inside every batch.

Separately change all routes or each type alone at only the best two
development blocks by single-layer reconstruction score. Include the
single selected block. Measure the same value errors, and supply the
resulting U value to an ordinary left-operand recipient, changing the
U read but no other read at the first selected site. Decode freely.
Use the 200 four-corner left-digit problems and all four clean
answers as before, scoring (10c+u)b. The reconstructed U inputs stop
before the operator. The target has the alternative tens and original
unit. Compare with U from the actual prefix, and check the clean row
and a direct source in the same decoding layout. The wider grid was
chosen after seeing early development traces in 0.8B.

## Is the first MLP a common input stage?

In the earlier Qwen2.5 implementation changing only M0's output at R
yielded the other product on 2,189 of 2,204 eligible changes. Restoring
the two heads' value reads left one. Test the same operation in the
six digit-tokenized checkpoints with all original choices frozen.
On the 200 free test changes, compare the first MLP, the output
projection of the first attention or recurrent layer and the whole
block 0 residual at R. Also intervene at M0 in the reverse direction
and substitute a write from a fixed development left operand with
the desired multiplier. Check whether a changed M0 write alone can
supply the downstream read, and whether reading the old value blocks
the effect, at the two selected heads or all query heads. Keep the
value destination at R itself intact in its own branch. Each selected
head control has a matched reference on the same generated tokens.

Make no model-specific changes to the location of the initial write.
In architectures that gate or normalize the output it is measured
before the outer gate or normalization. Situate any failure relative
to replacing the full first-block R state. Record the signal going
into the LM, not just the suitability of a layer as a readout.

## Supplying the tens digit through one convolution tap

Use the fixed-prompt task again in Qwen3.5. Build a table from nine
one-digit prefixes ending at T. For each preceding recurrent block
store the pre-convolution V projection of T. Construct a prefix ending
in the desired U, always using the background tens (2 or 8). Inside
each depthwise convolution, make just its output at U respond to
the desired tens digit by looking up that V projection for the
one-step lag. The update at T retains its original inputs. Neither
the T tokens nor their other projections are changed. Read the
resulting U values at both evaluation sites. Combine them with the
usual multiplier table in the constant prompt, without changing the
T value at either read. Include the second experiment that gives
the true T value to the two reads. Use separate passes to obtain
the ordinary U values and verify the unrestricted reference.
The primary question is how well the single tap together with the
digit-indexed tables recovers the requested product, relative to
omitting the tap, or using a natural U value. Also change the tens
digit in that tap to another held-out tens, with all other routes
unchanged. Score the predicted wrong product too.

Rank individual channels before collecting answers. The contribution
of the T digit to the input of a channel's convolution nonlinearity
equals the lag-one weight times that digit's V projection. Rank
by the sum of squared centered contributions across the nine digits,
pooled across blocks preceding the later of the two read sites.
Compare the top 0.1%, 1%, 5%, and the shortest prefix with at least
95% of the pooled sum. Use a complementary set and three random sets
of the latter size. Report two fixed backgrounds and the intersection,
without selecting by answer. Compare dropping the same lag in a
natural computation separately from the fixed background results.

In an intact run cycle through the six test tens in increasing order,
leaving the units and multiplier intact. Insert just the V projections
of the new tens at the convolution lag feeding U, at every recurrent
layer before the later of the two reads. Leave all outputs of this
convolution at other positions alone. Also test the reverse substitution
in the alternative equation. Keep every other native computation.
Use the same channel sets. Partition layers into those before the
first read, between the reads and after the second read. Swap just
the Q and K projection inputs to that lag as a control. Test sufficiency
of passing on the change through only the U value reads at both sites,
and interruption by taking those reads back from the original.
Also test the natural T and U value substitutions. Compare against all
539 model completions as well as those with both native products correct.
These tests follow the 0.8B route analysis. They are exploratory.

## The first attention write

The 0.8B run gave zero out of 200 for M0, but 195 for A0 and
200 for the full block 0 state. Mirror the downstream mediation
test of the M0 effect for A0. Keep the same choices, cases, references
and definitions. At the source include controls crossing the two
writes, since the first MLP normally sees the changed attention
response and can mediate its effect. In particular hold M0's R
output at the ordinary write as A0 is changed. Pass on just that
induced M0 write in a second comparison. An attention write can
identify an input even in a recurrent block. This gives no evidence
by itself about which operations inside the block produce the write.

## Ranking convolution coordinates by the effect of a change

In 0.8B the top set by 95% of pooled variation did not recover a
single whole product on either constant background. About 87% of
that variation came from after the first read. Restrict attention
to the 12 recurrent layers before block 15. Rank lag-one V channels
using only the 60 directed development contrasts and the resulting
change of values at U. Let z be one binary switch per channel and
interpolate the switch along the line from all zero to all one.
Rank channels by the mean gradient of the projection of the resulting
U change onto the true change, using eight equally spaced midpoints,
pooled over all contrasts. Keep signed contributions, largest first.
Include rankings by the magnitude of integrated gradients and the
pooled variation before block 15. We use gradients only for selection.
The actual intervention switches discrete inputs at the convolution.

Evaluate the signed ranking at powers of two, including 1 and the
full width. Select the smallest prefix with development squared error
within 0.10 of the full lag-only intervention. Compare with the
complement, magnitude ranking, variation pooled across layers,
variation normalized within layers and five random masks with the
same budget in each layer. Evaluate on 300 directed changes and give
the resulting value to one U read on the previous 200 whole products.
Check no change and the full-size intervention on the same layout.
Report the fraction of physical channels and the share of the
variation selected. This analysis is conditional on the first read
in the 0.8B example and was motivated by its initial results.

### Which convolution coordinates pass the tens digit?

The first gradient mask chosen on the three usual development tens gave
good value reconstruction there and lost most of its effect on other
tens. We test a second form of generalization. Cover all nine tens at
calibration. Hold units fixed at 0 for one list of scores and at 5 for
another. Each list uses 72 ordered pairs of prefixes and sees no operator,
multiplier, or label for the current problem. Use the 0 list only at
units 5 through 9, the 5 list only at units 0 through 4. These are two
different masks and a weaker generalization test than held-out tens.
Compare scores restricted to the same unit but the original three tens.
Measure signed integrated gradients of the projection on the natural
change of the values at U at block 15. Use eight midpoint steps.

Keep 16, 32, 64, 128, 256, 512, 1024, 2048 or 4096 coordinates, their
complements and one deterministic layer-count matched random set of
each size. Use the original 300 value contrasts and 200 left-digit
changes. Additionally test those masks directly at T to U on 539 free
decodes, where changing all 24576 coordinates had given 539 exact
transfers. No choice of size will be justified on that panel. Report
curves, any numerical differences between truncated prefixes and live
input values, overlap between the two masks, and both original and
substituted answers. These tests characterize this model and operator.

### What the lag-one intervention changes inside a recurrent head

In the 0.8B network changing the lag-one value inputs through the last
recurrent layer before block 15 switched all 539 products. A change to
the convolved value at U affects the current response and future state.
Separate these two consequences. Use the same cyclic tens change and
the original 539 cases without further selection. Recompute the native
response for the current input twice, once with the new lag-one value
and once without it. Copy just the change at U or just its effects in
later positions. These interventions affect only the direct effect
inside each block. Downstream blocks see earlier changes.

For fixed current input the pre-normalization response difference
at U is beta times the dot product of normalized Q and K divided by
the square root of key width, times the change of the convolved value.
Insert that predicted shift directly with the ordinary state update in
place. Measure its numerical error against the two native responses.
Remove dependencies by averaging the scalar in each head and the
non-lag preactivation of each convolution over the 30 development left
prefixes (three tens by ten units). The two averages together give a
fixed difference of two table entries computed before seeing any test
equation. In this condition the changing tens contributes only a single
vector per digit and layer at U. The vector does not specify the units,
operator, multiplier or answer. Test its effect when negated, for a
different digit, and when restricted to early blocks. Restore or pass
the affected U values at 15 and 19. Use the existing four-token test
and record errors as well as successes.

## Transfer prediction for the larger recurrent checkpoints

In the 0.8B model a change to the immediate response at U, with
the recurrent states left alone, produced the alternative product
in 537/539 trials. A table with fixed factors and fixed non-lag
preactivations achieved the identical successes. We test the same
local formula in 4B and 9B-Base, using the first read at block 19
and the second at 23. We expect an advantage of the immediate effect
over the one mediated by later positions in the same recurrent block.
Check whether the fixed table still achieves at least nine tenths
of the successes of the unrestricted lag edit. The inputs,
directions, 30 development prefixes, variants, 539 test equations,
and full-output criterion are unchanged. We store every per-block
squared error before checking generation. A weak lag edit cannot by
itself validate or refute the algebra of the response formula.

## Stability when the two searches see disjoint equations

The nine development scans agree on the site of the largest fall
and the best isolated value read. These interventions are related,
and both searches used precisely the same equations. Split the
development set into disjoint halves by entire left inputs. In each
of 5,000 random splits choose a drop from one half and a value
read from the other. Repeat reversing the halves. Use the existing
ranking and tie breaks. Count both agreement and recovery of the
original shared site. Also rerun the choice after excluding each
development tens digit. Examine the stability of the two-head
choice and receiver MLP at the original block under resampling
entire left inputs with replacement. These are descriptive
sensitivity tests on the same finite data.

All simulated disjoint splits recovered both selected sites. We then
checked the stronger statement for every subset of each size, holding
the recorded per-equation outputs fixed. Require a strict win on exact
hit counts at each criterion, without the margin or block-index tie
break. Against any competitor sum its disadvantage over the k least
favorable distinct left operands. Save this worst value for every
subset size and exhibit a witness set for the last non-strict size.
Test the sorting procedure by direct enumeration at sizes one to three.

## Fixed expert routes in Qwen4

The earlier opposed-donor experiment revealed three experts selected at
the equals sign on every recipient, 63, 86 and 135 in M32. This observation
uses the evaluation equations. The following test of their contribution
is exploratory. Use all 606 opposed contrasts and first-token decisions
with the same prefix. The two recipients with changed inputs differ
only in which expert outputs they get from the donor input. The shared
path and residual are always the recipient's. Keep the recipient expert
indices and their routing weights fixed. Test all subsets of the three
experts and the five other selected experts as a fourth group.

Test another explanation of the null effect of changing only the route.
Keep the eight ordered recipient weights and move them to (i) the eight
highest ranked experts outside the union of recipient and both donor
routes, or (ii) five uniformly sampled sets in random order outside
that union. Use a single alternative route per contrast for all three
inputs. Include the alternative route applied to the recipient input
itself. To isolate dependence on that background, add only the difference
between each donor and the recipient processed on that alternate route
to the original recipient expert output. Compare the same with the
difference norm matched to that of the original route. Include both
actual and norm-matched changes for the subsets. For the latter, zero
changes stay zero. Log norms and cosine similarities before casting the
intervention to the activation dtype. Check that direct expert calls
reproduce the original weighted sum, all interventions are limited to E,
and sham tokens and digit logits coincide with the native recipient.

Score both donor decisions separately and as exact patterns, with the
same eligibility as the factor test in experts.py. Also record the
signed change in the difference between first-digit logits of target
and recipient for the second donor relative to the first. Empirical
sensitivity to the weighting of cases uses 10,000 resamples of recipient
left operands. Subset marginals in the 4-group game summarize interactions
conditional on these fixed inputs and routes. The other five experts
form a single player. A route outside normal support can degrade the
whole MLP, so distinguish an absolute substitution from the isolated
and norm-controlled change. The intervention cannot establish that the
router is redundant or that an individual expert implements a digit.

## Does the change in expert 135 matter to free generation?

On the first 72 cases of the 606-case expert subset study, changing
just expert 135 gives the donor digit pattern on 45. Neither 63, 86 nor
the remaining five together give a single hit. This observation determines
which expert to follow during free generation, so the test is exploratory.
Use the earlier 200 right-operand substitutions with distinct hundreds.
Score the first digit and the whole answer, including the newline, on
the same queries in all conditions. Maintain a second copy with the same
emitted tokens in each case. The original skip and the edited skip refer
to the residual path around M32. Use the all-head value read in block
27 or the earlier selected four heads of block 27 with all heads at 31.

On the edited skip, restore all of M32, only the input to 135, only the
input to 63 or only that to 86. Use the actual chosen route and actual
weights on the edited branch for single restorations. Test the converse
with the edited skip but all of M32 restored except the input to 135 on
the original route. Compare allowing that response only at E and only
later. Also supply the change in 135 alone on the original skip and
compare all of M32 on that skip. The two individual roles 63 and 86
are controls chosen by route frequency. Record whether 135 was actually
selected at each query and the unconditional rate of complete transfers.
No manual amplification. If the expert is absent, there is no edit to
its input. Other modules can respond throughout.

Every weighted expert computation used without interchange must be
exact for its original route. Comparisons are within the same layout.
The three answer digits and the newline generally require different
queries, and some queries may not select a given expert at all.
