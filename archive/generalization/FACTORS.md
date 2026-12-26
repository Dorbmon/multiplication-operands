# Where does the dependence on the starting multiplier go?

The key at block 16 accounts for only part of the difference between
n times 1 and n times 2 after supplying the same value of d. We saw
the two-way block screen and its replication, plus the discovery panel
of KEY, before designing this factorial experiment. It is a follow-up
on known inputs. No estimator here licenses an assumption of independent
or uniquely identifiable pathways.

## Five independently assigned inputs to block 16 and above

Use Qwen2.5-0.5B. Choose a or h for each bit. Set R's value at
block 16 directly from n times d for all answer queries. Keep the same
recipient history in all sources in each calculation. Use a separate
pair of reference branches for every combination.

* K. The key at R at block 16.
* Q. The queries of all heads at E and subsequent positions, in that block.
* C. Keys and values of E and subsequent positions, in that block.
  Tokens before R are identical for both questions and contribute
  their unmodified entries.
* S. The residual at E and later positions that bypasses block 16
  attention and is added to its output before M16.
* L. The whole state at R entering block 17. Leave it intact and select
  whether the underlying question has multiplier a or h. Control all
  other routes above. The key and value exchanges at block 16 apply
  only to queries downstream of R. In particular the output of block
  16 at R must agree with its reference.

The terms Q, C and S collectively cover the effects of earlier layers'
readings of R on subsequent positions. Q affects both the attention
on R and the relative weights of the other positions. C can affect
those weights too. S reaches later computations independently of this
attention. L permits future layers to read R directly. This is a
partition specific to this architecture, site, direction and baseline.
On every step compute unmodified copies for both a and h on that
branch's current history. Ingest no correct answer token. Preserve
normalization, output projection, MLP activation and residual additions,
including native bfloat16 rounding order. Identical source assignments
for all bits must recover independent direct value replacements.
Switching only K must recover independent direct key and value
replacements. Identical generated tokens, digit logits and newline
logits are required in those four checks.

## Outcomes

Take all 32 combinations of sources on the 208 discovery requests,
the 1,064 test requests and the 912 control requests. Count exact nd,
na, nh and other outcomes through newline. Compare how the K effect
depends on Q, C, S and L. Summarize by changing just one input on
the otherwise-a or otherwise-h background and by averaging marginal
effects over all 120 orderings (Shapley values). Report negative
effects. Also report the second differences for K and each other
factor, averaged over the eight assignments of the remaining three.
These equal weights are descriptive. They neither measure a fraction
of causal necessity nor have a unique interpretation for shared or
opposing signals. Use 10,000 percentile resamples of the left operand
with all of its requests attached. Report comparisons with matched
n and d when studying a=1 against a=2. Include both prefixes only
if run and labeled explicitly. The principal study uses the original
two demonstrations as in KEY.
