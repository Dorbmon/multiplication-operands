# What does Qwen4 read from the preceding position in block 38?

In the original prompts in RECURRENT.md a change to the previous
position did not flip any first digit on its own. Combined with an
exchange of expert 135 it raised the number reaching the other leading
digit from 537 to 1225 of 1318. The lag in the local convolution by
itself gave 1119 and the recurrent memory 712. Does the lag convey
the identity of the right digit or a function specific to the
particular equation? The following tests use the same 659 pairs,
the new examples, and a subset with additional matched sources.
We designed this follow-up after seeing the original results.
The transfer experiments use only the first token after the prompt.

## The local calculation

Keep the memory at the right digit R, the pre-convolution vector at
the equals sign E and both scalar update controls fixed in the
current run. Swap just the contribution from R in the depthwise
convolution at E. Retain every preceding position including R itself.
For fixed channels the activation is

    SiLU(sum_{j=0..3} w[-1-j] * input[E-j]).

Test all QKV, Q, K, V, Q and K, and their complements. Require the
full swap to match the exact token and ten logits of the earlier lag
test in both the original network and after changing expert 135.
Test the top 1, 2, 4 and 8 value heads chosen by the preceding
development ranking after the gated normalization, as well as the
complement. Also change V for the selected heads alone before
convolution. Adjacent value heads share Q and K, so always intervene
after the grouped query/key expansion when testing complete heads.

## A numerical prediction at E

Let q,k be the normalized query and key in one value head at E,
including the query scale, and v the convolved value after SiLU.
Let S denote the recurrent state through R, gamma the exponential
of the log decay, and beta the update strength. The unnormalized read
can be written as the sum

    memory = gamma * (q - beta * dot(q,k) * k)^T S
    local  = beta * dot(q,k) * v.

Compute the ordinary state through R in float32 using the exact
convolved input history and the layer's own gated update rule.
Independently expand the four-term convolution in float32 using the
weights, explicitly omitting the previous input when adding the new
one. Compare first to the arithmetic using the convolved vectors of
the original module, and then test the explicit expansion. Account
for native rounding, normalizations, scales and the head assignment.
Change only the unnormalized output at E by the difference between
these calculations before and after the substitution. Test each
term alone, and verify that the joint calculation predicts the
effect of the actual lag edit. Also apply the coefficient of the
value change alone with q,k fixed and compare to the actual V edit.
Record agreement as well as hits, change in donor minus recipient
margin, whole-digit-score error and activation errors. A result for
the memory term here concerns use of the **same** earlier state
with different addressing at E. It differs from an edit of memory
at R in the previous study.

## Same product, different source for the lag

For each original pair n*b, n*d with b<d look for m,p such that
m*d=p*b, m!=p. Neither auxiliary left number shares a tens or
units digit with n. Require m*b, m*d, p*b, p*d to be three-digit
equations in the 613-fact grid and the common product to have a
different first digit from either principal endpoint. There are
2251 possibilities across 381 pairs. Uniformly draw one solution
per pair with a fixed seed, using no model outputs. Evaluate both
directions. In reverse exchange the roles of m,p and b,d.

Under the fixed expert exchange, replace the lag at E with signals
from m*d (D) or p*b (B). These prompts give identical answers.
Compare D vs B in pairs, with all four sources m*b, m*d, p*b, p*d
to measure the right change separately at each left. Also test the
unchanged expert for D, B. Keep the target equation n*d fixed
throughout comparisons. Count all hits and reciprocal hits. Report
the six-endpoint clean sensitivity and gains and losses under
resampling of the original left operand. For D and B examine QK
and V separately, and restrict the lag to the top two responding
heads. Compare changes from a balanced table that averages each
digit on a common set of development left operands independently
of n. The table uses 50..59 and 80..89 except 82 (19 inputs) for digits 2 through 9,
which guarantees three-digit products. Evaluate it on all 659
pairs. No answer tokens enter a table. Inspect both demonstration
sets with their own balanced table and the same ordering of heads.
Differences of the A38 interventions conditional on the earlier
exchange do not imply that a lone late read computes an answer.

Before running the experiment we checked for overlap with the new
examples. Exclude 82 from the balanced bank at every digit because
82*4 occurs among those examples. Three of the 381 sampled auxiliary
pairs use an equation seen in the new examples. Keep the complete
panel and report a sensitivity analysis excluding those three pairs.
