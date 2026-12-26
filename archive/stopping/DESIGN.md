# When should the model stop?

Motivation from free transfer in the other answer lengths. In the broad
panel with the original prompt, many failed substitutions stop or continue
at the old length. Test the decision after exactly two digits. A valid
decision is a newline for a two-digit answer or a decimal digit for a
three-digit one. Any other token is a failure. Score exact tokens and
new-line versus largest digit logit margins separately. The hypotheses
and sites below are exploratory.

Use the same two prefixes as in the broad panel. Exclude the original
demonstrations from the domain. Use all development equations with left
tens 2, 5 or 8, all others for evaluation. Two separate panels:

* Right change. Hold n fixed and change b to d so the answer changes
  length. Use the H7,H8 mean edit from the equals sign through each
  generated token. During the screen supply the desired first two
  answer digits to both recipient and donor. Compare against the same
  operation with no H7,H8 edit. These histories may be improbable in
  the recipient. They isolate the decision with the history fixed.
* Same digits. Find every pair where the shorter two-digit answer and
  the first two digits of the longer one are identical. For example
  12*1=12 and 14*9=126. Use both directions. The two inputs here can
  differ on both sides of the operator. No block 16 edit. Require both
  endpoints to be clean-correct, so the history belongs to both equations.

At the query after two digits only, replace the cached key and value for
one position at one block by those of the source. Test every block.
For unchanged left input only R, E and the first answer digit can differ.
For the matched panel test them and the tens position, units position
and operator. Verify that replacing all changed positions everywhere
reproduces the source (ordinary runs), and that a self transfer changes
nothing. Select a site separately on each development panel by maximum
length hits, mean new-direction margin, shallower block, earlier source
in that order. At the selected site test keys and values individually and
test all query heads with KV changed only at one head. Pick the top two
heads on the same criterion. Freeze both selections before test. All
data retain the full-vocabulary decision and all digit and newline scores.

Next test completely free production for length-changing substitutions.
The donor follows exactly the recipient's generated history. Change a
cache item only at the decision query in addition to the H7,H8 mean
edit. Restore the cache entry afterward. Compare with fresh interventions
at M0, the value reads, and other positions. In the same-digits panel
also test two fixed donors per length that do not share the recipient's
number. These controls should differentiate a generic length signal
from transfer of an entire solution. A donor is always an explicit
conditioning signal and the study does not claim sufficiency in isolation.

## Combining sites

The single-site scan yielded zero length changes in all 144 conditions on
the matched development panel. Test every subset of the six possible
positions across all layers. Test every layer taking all positions. Look
for a short combination of sites by adding the best remaining block at
each step (all six positions), breaking ties by directed logit margin,
then lower index. Stop at the first set with at least 90% donor-length
decisions on eligible cases, or after six steps. If six fail the threshold,
report that failure and keep that set. Otherwise remove the least harmful
single site repeatedly as long as the threshold still holds. This procedure
does not guarantee the smallest set. Evaluate the same choices unchanged
on the test pairs in each prefix. Test each MLP's final write at this
query as well. All choices are made on the development equations. The same
single-site prompts recur here. As a control use the four fixed donors to
supply the chosen set on each matched prompt with the common answer history.

## Free answers

The query screen produced a shared site, block 19 reading the first digit,
and heads 3 and 4 for both right-change conditions. Evaluate these choices
and the set from the matched experiment on all right-change test cases.
Reuse the development value table fit under the original prompt without
refitting. Compare changing H7 or H8, both or all heads, and prompt-only
or generation-only changes. For the earliest write at R transfer the
actual donor's MLP 0 and remove either the pair or all block 16 reads
of the new R value, at all queries or only after two digits.

To test incremental improvements on the chosen pair intervention, generate
the first two tokens without a teacher. Process that history under the
target equation to construct the donor bank. At query 2, substitute the
selected sites, their keys or values, or one of several position sets
across depth. Revert the older cache entries immediately afterward and
let the current token's stored state change as usual. Check a self swap
and no change against unmodified pair transfers. Record the full greedy
sequence to four tokens and score through its first expected newline.
Never make a transfer decision based on a ground-truth answer here.
