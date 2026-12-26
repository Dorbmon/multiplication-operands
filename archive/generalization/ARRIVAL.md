# At which reads do the two terms separate?

## Motivation and predictions

On the Qwen2.5-0.5B CUTS panel, changing the complete inner expression
gives the Inner pattern in 46 of 186 trials at the entrance of block
14 and none at 15. The corresponding counts for the Outer pattern from
changing the right addend at 16 and 17 are 26 and zero. Each trial tests
both directions with a product and an addition donor. Can a small set
of attention heads explain each change? The following choices use
these depth results. No head results on these questions have been
inspected. They should not be interpreted as a fresh validation of
the original depth choice.

## A four-answer test of a head subset

Let y=p+c=q+g be the common unedited answer of the recipient (a*b)+c,
the product donor (e*f)+g and the sum donor (u+v)+g. Here p=ab, q=ef=u+v.
In the Inner test, give the original equation the states of one donor
through the closing punctuation at block 14 and check for q+c. Reverse
the roles and check for p+g. Repeat with the other donor. For the Outer
test change just the right addend at the entrance to block 16. The
predictions are now p+g forward and q+c backward. Neither test involves
writing any activations from a prompt giving the desired new answer.
Literal recombinations supply separate, unedited positive controls.
Score the canonical target at each step via causal prefixes with a full
vocabulary argmax, requiring newline. Predictions following disagreement
are never interpreted as continuations. This differs numerically from
free generation in CUTS. Use comparisons within the new layout.

Compare the earlier insertion at the input with the later insertion
at the output of the block. At positions following the inserted segment,
record the native and earlier-insertion head outputs immediately before
the output projection. Queries at these positions have identical states
before attention. Give selected heads the earlier-insertion outputs,
leaving all others at their original outputs. The changed attention
can reach the rest of the network through the block's MLP and skip.
For the main comparison restore the segment itself to its original
output. This prevents later reads of the alternative segment. For
the full set, single-head and leave-one-out comparisons also give
the segment its output from the unmodified donor. Copying the
contextualized addend at output differs from leaving the earlier
change free to propagate at that location, since the recipient's
earlier inner expression differs. The inner segment has no such
difference. Check the end conditions exactly. Split the effects at R,
the equals sign E and the generated digits D when the segment is
the inner expression. When it is the final addend split E and D.

## Selection on 186 sets and tests on different arithmetic triples

Screen all 14 single heads and all 91 pairs for the comparison
without later access, separately for the two tasks. Rank first by
the count of cases with all four predictions correct, then by total
correct predictions and finally in ascending order by head indices.
Use all cases for selection. Keep each selected head and pair fixed
for evaluating a second set. Measure the effect of removing each such
pair from the full change too. Do not claim a minimal set.

The new questions use the same two demonstrations and digits 2 to 9
inside both operations. The original panel required the three pairs
of inner arguments to be disjoint. Relax this to distinct digits at
each corresponding position. Omit cases with an inner pair having
equal sum and product, or where the last digit alone in the original
multiplication from the sum donor gives q. Require all of y, q+c and
p+g to be two-digit answers. Exclude every old (p,q,c) and its
reverse (q,p,g). These conditions give 80 ordered triples. Choose
one valid realization per triple uniformly using seed 67498.
The same arithmetic facts and reversed triples can still recur.

Report all requests and the subset where all six ordinary answers are
correct. The small number of strict cases and extensive reuse of
facts limit the interpretation. Even a full success can reflect the
movement of arguments enabling subsequent recomputation. The test
locates where the inner term can affect the rest of the sequence.
It cannot in isolation establish that the signal equals an evaluated
intermediate product.
