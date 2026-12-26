# Can the same read move a multiplier to a longer equation?

## New panel, specified before inference

A useful multiplier message should be usable when the source token is
at a different position, the left operand has a different number of
digits, and even the answer must change its length. Test these changes
together while the **complete product is the same** for the original
recipient and the donor. We chose the sites and expectations below from
earlier studies with two-digit left inputs. This is an internal prospective
test on different left operands and lengths. The numbers and digit
vocabulary are still familiar, and model training data are unknown.

Use the ordinary two-example prompt. Take every recipient n times b with
three-digit n except the 74 left numbers from the earlier 80-case long
extension. For each d from 1 to 9 different from b, keep the request if
n times b equals m times d with two-digit m. Exclude the demonstration
multiplicands 23 and 67. This gives 1,207 requests with 328 distinct n.
Every d exceeds b. The original product must have three digits.
In 757 cases the target n times d has four, in 450 it has three.
All requests count irrespective of ability to do the original arithmetic.

Use all 1,207 for Qwen2.5-0.5B and Qwen3.5-0.8B. For Qwen4-35B-A3B
take one request per left operand n (328), uniformly within each n with
seed 432603, for resource reasons. Also report the two small models
on this identical subset. The selection uses neither model behavior
nor the identities of correct endpoints. All conditions are freely
generated over the entire vocabulary for five steps. Require a canonical
answer with newline. Keep separate the first token, correct answer
length with newline, whole answer, and agreement with the clean target
run (including shared errors). Report an additional analysis on cases
with both recipient and target entirely correct. This condition does
not use the shorter donor's output.

## Sources and changes

Compute value entries for all necessary *two-digit* prefixes, physically
ending at the multiplier. Exclude the equals sign as well as the answer.
For each intervention the recipient remains n times b. Change only a
read from R, using values after value normalization where present.
Reset the head outputs for queries up to and including R. Isolate any
subset of heads by restoring all others before output projection from
an unmodified copy of the input on the same generated history. Include
an identity control. No source query, key, attention weights, output
gate or residual at the recipient's multiplier is replaced.

* Compare the value of d from m times d in every head at the identified
  block with its value in the ordinary target equation n times d at that
  block. In the latter case, the causal value at R can be read directly
  in a simultaneous clean run.
* The primary group at Qwen2.5 block 16 is H7 and H8. In Qwen3.5 at
  block 15 use H0 and H3. In Qwen4 at block 27 use H9, H10, H12 and
  H13. The remaining tests in this list use the short prefixes.
* Compare the group to all other heads together, and to using b from
  m times b in the group. Change just the first query at the equals
  sign, or just the subsequent queries. In the two small models
  change each member of the pair individually as well.
* With the group edit in place restore just the MLP write to its
  unedited value on the same histories at M20, M19 and M32 respectively.
  In Qwen4 also try every head of block 31 alone or in combination
  with every head at block 27.
* Check clean vs identity logits and tokens exactly. Use the same
  batch whenever comparing interventions. Save the short-prefix values,
  the six model and site identities (three reads and three receivers),
  all generated IDs and scores of digits and newline.

## Predictions

The primary comparison is the number of exact n times d answers after
the group edit versus the complement and the same-right control. We
predict positive paired differences under both comparisons in the full
panels and the length-increase subsets. We expect changing the selected
group at all queries to outperform changing only the first query in
the two small models. The previous Qwen4 test suggested little gain
from the later queries in the same block and an additional benefit
from combining the two blocks. For all three models we predict that
holding the selected MLP will reduce exact transfers. Report losses,
ties and reversals. Estimate intervals by resampling distinct left
inputs with all their requests, accounting for unequal cluster sizes.
Many left inputs share the same donor and decimal digits. Also compute
the effects holding out each digit d in turn. Intervals describe
variation with the finite inputs, with no inference about new model
families.

The design shifts several things at once. It can show transfer of
the same value across positions. A failure might reflect a dependence
on answer length, different algorithm, new left inputs or mismatch
between code and context. A clean failure can be informative about
agreement with model behavior even when the arithmetic is wrong.

## Expanded Qwen4 panel

After the two smaller models were scored, before the first Qwen4
pilot for this test, we expanded Qwen4 to the same 1,207 requests.
This includes all 757 length increases. Retain the planned sample
of 328 and its 275 length increases as separate analyses in every
model. All other choices of positions, heads and comparisons stand.

The extension makes a further test possible. In the smaller models
we found paired requests sharing n and d but starting at 1 or at a
higher multiplier. We had chosen these pairs after looking at
Qwen2.5. Take the smallest higher multiplier available in each
case. There are 208 pairs for 135 different n. Evaluate the same
comparison in Qwen4 before and after combining the reads at 27 and
31. In the Long condition the donor is exactly the same n times d
for both initial questions. Check that the two ordinary target runs
give identical generated sequences.
