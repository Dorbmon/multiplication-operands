# Must the first digit change for the equals-position effect?

In the 200-contrast Qwen4 experiment, restoring expert 135's ordinary input
at E erased all 180 exact transfers from a two-site value intervention.
Every target required a change in first digit. An effect confined to that
first decision could therefore look like a dependence of the entire
calculation on expert 135. This follow-up also reflects the continuation
tests with digit assignments. It uses actual multiplications.

## Keep the leading digit

Use the existing 300 test directions for which the first digit stays fixed
and both remaining digits change. Also repeat the 200 earlier directions
where the first digit changes. Keep the two value reads fixed to the four
selected heads of block 27 and all heads of 31. Do not reselect any site
or expert. Run the same controls for the input to expert 135 and the M32
write, including each alone or with the other changes. At the two ends
give M32 the ordinary and edited input to 135 either at E or later. Include
the controls for 63 and 86. An exchange uses the routing and weights of
the condition at the destination. The skip and other layers remain free.

Score the candidate by supplying all three desired digits to the model
and checking each full-vocabulary greedy decision against the exact
answer through newline. Score the ordinary products independently. No
source has access to the desired answer at E. Verify the first two
predictions agree with the ordinary run when only the future suffix
differs. Compare the previous free results on the common 200 requests
and note numerical changes. The layout and sequence length are different.
Use changes within each run as the main comparisons.

## Which input to the expert?

For the 300 cases of unchanged hundreds, construct donors m times e
with m different from n and e different from the original b. Require
the same first digit and both subsequent digits different from those
in the original nb. Exclude the two demonstrations. Define five sets
by agreement with the intended nd.

* 0. Match neither remaining digit, with e different from d.
* 1. Match units only, with e different from d.
* 2. Match tens only, with e different from d.
* 3. Match both remaining digits, with e different from d.
* 4. Match no remaining digit but set e=d.

Use all 215 directed cases with all five available. Choose one donor
per group with a fixed seed independent of the results. Include the
unaltered n times d as a sixth source. Supply each source's expert input
only at E to both the ordinary recipient and the two-site value
intervention. Also change just the M32 write at E in an ordinary
recipient. Control for a canonical answer on the original questions
and on every donor. The question is whether a donor matching more
product digits better supports the intended continuation than one
matching the multiplier. The donors differ in other ways too. A
successful transfer cannot establish a basis of literal decimal digits.

Report all requests, and use exact endpoint eligibility separately.
Compare the first two digits and the whole answer including newline.
Resample by recipient left operand over 10,000 paired bootstrap draws.
Never interpret predictions following a divergence from the candidate
as a freely generated alternative answer. These questions reuse the
operands of other studies.
