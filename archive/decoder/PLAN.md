# A small decoder that writes the whole product

This is an exploratory continuation of calculator/DESIGN.md. The fixed
four reads plus six later heads and position-averaged omitted heads gave
391 exact answers on 539 cases, 379 under the second prompt. That
calculation needs 38,912 MLP channels, a copy of the source checkpoint
and its inference software. The 384-channel programs in compact address
the first digit. Here we ask whether a restricted set of **nonlinear**
responses can support a free calculation of all the digits and a
decision to stop. The limit on the nonlinearities does not imply that
the corresponding down-projection columns alone would suffice.

## Freeze the experiment

Use Qwen2.5-0.5B and the earlier split, prompts, four reads and six
later heads. Reuse the fixed cache, prefix entries and history bank
from the calculator. Test adding the second right head, H8, separately.
The training inputs are the same 261 ordinary development equations.
Freeze every decision before scoring 539 test equations, under each
of the two prefixes. There is no independent split from the earlier
studies. Neither answer accuracy nor agreement on test determines
the channel count.

1. Run the existing bfloat16 calculation again with only position
   dependence in the omitted attention heads. Compare all greedy
   predictions with the previous archive. Record the states with no
   operand dependence once per prefix. Recompute active attention
   and MLPs in double precision. Use the ten digits and a newline
   as the output alphabet. The decoder never receives the product,
   its length or the correct prefix. Stop at the first newline or
   four predictions. Check differences from using the entire
   vocabulary on those same histories.
2. At block 16 all queries are independent of the operand values for
   a fixed history. Write the difference of each active head explicitly
   from replacement of one or two entries of the attention sum. The
   two left heads H10 and H11 and the two right heads H7 and H8 all
   have disjoint roles in these conditions. Store the constant state
   at each history, query vectors in those heads, normalized attention
   sums, and fixed, independent banks for each operand position.
   Verify each step against an independent full attention calculation.
3. Keep later attention responses at their constant values except
   in B18.H12, B19.H3, B22.H0, H3, H4 and H6. Each of these six
   heads still has its own query and uses keys and values at and
   after the equals sign that can depend on the two operands.
4. Use full MLPs on development examples. Run four queries with
   histories produced by that same unrestricted calculation, filling
   a newline by zero only for the unused history. Use exactly these
   histories for measuring changes as well. For each MLP center its
   activation matrix by prediction step (four background rows).
   Greedily select columns of the centered matrix by the squared
   length remaining after projection off the span of earlier selections,
   weighted by the squared norm of the output column. Use a pivoted
   QR decomposition. Use the same columns at all steps.
5. Fit the omitted centered write on the retained centered activations
   by ridge regression without intercept. Set the ridge coefficient
   to 0.001 times the mean diagonal of the retained Gram matrix.
   Fold this contribution into the output matrix of the selected
   channels. The gate, up and norm weights are unchanged. The uncentered
   intercept depends only on position within the answer. This is
   a linear approximation to a restricted network's own activations.
   No arithmetic label, token from a correct answer or test prompt
   enters the regression. Report performance as an approximation,
   separately from the exact masked network with no correction.

## Evaluation

Use 128 channels per MLP as the main budget, 1,024 total. Also try
16, 32, 64, 256 and 512 per MLP. Use selections and corrections from
the original demonstrations under both sets, including the same
MLP intercepts. Compare variance selection, magnitude of changes
in projected writes, and three random selections at the main budget.
Evaluate the same masks with no correction. Zero nonlinear responses
from any one block, the whole stack or all but M20. Linearize at the
means of the development inputs at each step, or remove just
the product of gate and up changes at these means. Test the
role of each input read, restore H8 in addition to or instead of H7,
remove the six later heads, change the multiplier and vary the
dependence on previous answers.

The main outcome is the exact greedy product followed by newline
on all 539 left-out equations. Compare two- and three-digit answers,
first digits, length, agreement with the teacher and intact model
and retention of teacher successes. Resample entire left operands.
Report additional sensitivity to the 67 * 5 exclusion and overlap
with demonstrations. Derive a NumPy-only release with a reproducible
trace of the fixed 1,024-channel calculation. Keep all controls,
including alternatives that outperform it. Compression by linear
combination can neither establish a unique path nor demonstrate that
the selected channels suffice as a literal subgraph.
