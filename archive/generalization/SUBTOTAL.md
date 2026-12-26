# An explicit intermediate term

The tens partial product in a two-digit multiplication is not an explicit
operand in the input. Try a different case where the expression itself
specifies an intermediate. A positive result in this setting would not
establish a hidden schoolbook algorithm on the original prompts. The aim
is to find out when the intervention can give positive evidence.

## Frozen panel

Every row includes three prompts with the same answer and a different
prediction for substitution.

* Original (2*8)+1 gives 17.
* Donor P (3*4)+5 gives 17. Donor S (7+5)+5 also gives 17.
* Either inner result, used with the original final addend, gives 13.
  Copying the last factor of each donor gives 9 and 11. Moving both
  donor arguments but keeping multiplication gives 13 and 36.

Write p=ab, q=ef=u+v and p+c=q+g. The inner numbers range from 2 to 9.
The three groups of two digits are disjoint from one another. A digit
may repeat within a group. Exclude inner pairs with xy=x+y. The final
addends c,g are single digits 1 to 9. Require p and q to differ and
both p+c and q+c to have two digits. Use all 186 distinct triples
(p,q,c), choosing one set of arguments for each uniformly with seed
583289 except for the fixed illustration above. We use this illustration
before seeing any model outputs. There are few distinct totals and many
reused inner expressions. Do not count the 186 cases as independent
tests of a general arithmetic rule.

## Interventions

Use the literal demonstrations in subtotal_plan.py on Qwen2.5-0.5B
and Qwen3.5-0.8B. They include a product and a sum, both followed
by addition, with no text or instruction. The prompt ends at the
equals sign. Check that the digits are separate tokens and the
combined punctuation immediately before the last addend is one token.

Test the input to every block including block zero. Each replacement
changes one position in a normal forward pass. For each query use
the branch's own generated history. The shorter prefix used to collect
the intervention stops before any outer addend. In particular neither
the donor total nor the compensating addend g can be copied from a
later token. Test the following operators separately with both donors.

1. Replace the residual at the last inner digit.
2. Replace the residual at the punctuation after the inner expression.
3. At the latter position add a difference measured on the corresponding
   isolated inner expressions, with the equals sign in place of the
   outer plus. Use the same two worked examples in this test. The
   isolated expression stops immediately before any answer tokens.
   Add the difference in float32 then cast back to the model precision.

Also replace the punctuation state using the original expression with
its two factors reversed. This does not change the product. At the
embedding layer all the punctuation replacements and both isolated
differences must return the original predictions. Embedding replacements
at the last inner digit must reproduce ordinary changes to that digit.

## Scoring

Count free generation of the whole numeral and newline for each
case and require both donors to give the proposed new subtotal for
a paired success. Use all cases first. Also evaluate the subset with
the original and both direct target expressions correct, then require
both compensated source answers correct too. Evaluate the isolated
expressions independently. Score a last-digit-only rule, replacing
both operands under the old operator, and no change of answer. Require
the actual digit string in every comparison. Report the full layer
profiles and disclose any selection of a maximum on these same cases.
Sustained paired transfer, preserved answers under reversal, and
different predictions from operand copying would strengthen a subtotal
interpretation. Even this would allow transfer of an entire expression
and recomputation by later layers. We will not equate a failed transfer
with absence of the subtotal.

We selected the task and controls after seeing prior experiments,
inspected tokenization and counted the arithmetically possible cases
before inference. No arithmetic accuracy filter was used in construction.
