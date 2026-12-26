# Can the interaction be assembled from independent operand tables?

This is an exploratory follow-up to the reciprocal effects of the mixed
term in Qwen2.5-0.5B M20, Qwen3.5-0.8B M17 and Qwen4-35B-A3B M32
expert 135. Include Qwen3.5-0.8B M19 as a within-model comparison. The
test data are reused. The question is whether the **difference of mixed
terms** that controls the leading digit can be approximated without
measuring either operand in the presence of the other. In all tests the
recipient background, and the other experts in Qwen4, remain intact.

Use the same 431 matched pairs of rectangles. Test both directions
of each, with the original and a fresh demonstration prefix. Each
rectangle has corners B = n*b, L = m*b, R = n*d, J = m*d.
All four leading digits are distinct within each rectangle. Between
the two, B, L and R have the same respective leading digits and the
J digits differ. Also test a same-four-digits control. Reuse the 918
extra rectangles to test a forward change in an ordinary run on B.

## Independent operands

Let F(x,k)=(g,u) be the activated gate and up projection at the equals
sign. Estimate left changes from F(m,1) - F(n,1). Estimate right changes
by the mean of F(t,d) - F(t,b) over all 20 left inputs from 50 to 59 and
80 to 89. These dummy operands never occur on their respective sides in
the test rectangles. The secondary left tables use 0, 2 and the mean
of 0, 1 and 2. Also try t=10 alone. Use the frozen parameters to evaluate
an expert even on a dummy prompt for which its gate would be inactive.
Compute a proposed mixed term C* from the two changes in exactly the same
way as C. The table inputs use both operand values and no answer tokens,
predicted logits, product labels or prompts from the rectangles. The
oracle C, in contrast, uses B, L and R. The presence of the recipient
in the actual model is an important difference from a standalone predictor.

## Tests

1. Change J's write by the difference between two proposed C* vectors.
   Compare with the actual C exchange, deleting the contribution, and a
   full exchange. Score directions and reciprocal hits, requiring clean
   leading digits of the J corners. Also provide unfiltered counts and
   the subset where all eight clean first tokens were right. Put the
   strongest weight on the raw, unit-multiplier table with the twenty
   left anchors (One). Reverse the sign. Compare a donor matched on all
   four leading digits both directly and matched in change norm. Scaling
   the entire predicted difference to the true difference is diagnostic
   only because it uses corner states. Test both hybrid sources, first
   keeping the actual left change and substituting only the right
   estimate, then the reverse. Test the two gate times up terms separately.
   Deleting the actual C is a diagnostic using the true interaction.
2. Fit an additive approximation to the left table, one main effect
   for each left tens and each left units digit, using the 90 left inputs
   with multiplier 1. Test each part and their sum. Fit a linear trend by
   numeric left operand and another by numeric multiplier. Test the two
   together, when C* is proportional to (m-n)(d-b) times one fixed vector.
   Also test replacing only the left or only the right table by its trend.
   None of these fits sees a product or a successful edit as its label.
3. In a computation of B replace the activation by that from J, by the
   sum L+R-B, or by this sum plus C. Compare with a proposal that uses
   only the B activation, its gate and up projection, and the two
   independent changes. Evaluate both changes independently and jointly.
   For the joint proposal subtract C* as the additive control. Score
   changes in B, L, R and J digits. Also in a computation of J, subtract
   C and supply C* instead. The latter procedure uses information from
   the actual other corners. Compare to deleting C and adding it back
   with the opposite sign.
4. Qwen4 changes one expert's 512 activations. In the two dense models
   intervene at the MLP write after the down projection. This matches
   the earlier respective designs. Sizes and direction measurements use
   those coordinates. Test the native predictions of all the rectangle
   facts. Compare the reference reciprocal swaps with the preceding
   studies. Report paired contrasts, resampling matched leading-digit
   triples for sensitivity. The same individual equations may recur
   across triples and conditions. This is not an independent test set.
