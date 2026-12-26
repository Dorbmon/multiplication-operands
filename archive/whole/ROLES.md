# Can the same multiplier value support other operations?

## Motivation and status

The 99 changes in generalization/DESIGN.md identify block 34 in both
Granite checkpoints for each of five tasks. Heads 12 and 1 lead for
multiplication, heads 20 and 13 lead for addition and subtraction.
H12 and H13 are in the same group of five queries. They share their
keys and values, so it is possible to distinguish their attention
weights from the use each head makes of a given value. This design
follows those results. No observations from this new run were used
to choose the following comparisons.

## Inputs and frozen comparisons

Keep the mixed demonstrations. Use n with a test tens digit and
exclude every n in the earlier 99. For unordered b,d from 1 through
9 use every pair giving three-digit products and two-digit sums and
differences. Exclude the previous 200 multiplication contrasts in
either direction. This gives 473 pairs with 31 different n. Test
both directions and all three operations on exactly the same inputs.
All numbers and operands are one token, and every prompt has the same
sequence of positions. Generate number and newline without providing
any answer tokens.

Use the four-head set {1,12,13,20}, the multiplication pair {1,12}
and the other pair {13,20}. Report complete answers with both ordinary
endpoints correct across the three operations, always with unfiltered
counts too. Check complements, omissions, singletons and all heads.
The primary prediction is a reversal. In multiplication the first
pair will transfer more often than the second, with the other ordering
in addition and subtraction. Removing the preferred pair from all
heads should cost more than removing the other pair. Resample n and
keep all its pairs, directions and operations together.

## Disentangling the change

At the equals sign, a right value change contributes to head h by
the product of two factors. These are its attention probability on
the right position and the change in value of the group it reads.
Compute both from the ordinary prefixes of all three operations.
In each recipient, choose independently which operation supplies
the weight and which supplies the change in value. Compare the full
3 by 3 crossing for all heads, each pair and heads 12 and 13 alone.
Leave all other contributions and the output projection unchanged.
Changing the weight here only scales the injected difference.
It is a constructed intervention, without renormalizing attention
or modifying every output of the query.

As controls compare native swaps of the right value and the reconstructed
read, supply the literal value of the changed operand in another
operation, and exchange the attention weights of H12 and H13 alone.
With equal weights these two heads receive exactly the same vector.
Give each the larger of their two probabilities or give them a common
unit weight. Also test each pair using its within-operation weights but
the other pair's two weights in place of them, matching H12 to H13 and
H1 to H20. Each time compare ordinary downstream computation using
the given output projection. In the common-unit condition this can
be far outside the ordinary size of the update.

If the reversal survives cross-operation value changes, information
about the changed digit can be reused. If matching the weights abolishes
it, the read strength can account for the difference in that test.
If the same vector has different effects, the use of the vector after
the read matters. A head that reads the multiplier in one operation
might still serve other operations at different positions.

## Precision and controls

Use float32 with TF32 off. Start the intervention at the output of
the selected heads before projection. Run the other layers normally.
Leave the token after the number free of further edits. Check the
causal prefix, the two ordinary answers, a recipient-value sham and
the full and pair reconstructions against direct value changes in the
native attention implementation. Keep and report disagreements. Report
the number alone as a second score. Distinguish this from a new
terminator sensitivity analysis on the previous mixed prompts with a
two-digit right operand.
