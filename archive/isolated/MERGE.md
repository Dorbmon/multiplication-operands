# How late can the two reads first interact?

This follow-up was specified after the first two Qwen2.5 results on the
original demonstrations. For the 24*5 background we saw 96/349 first
digits from the gate and up changes, 35 from their additive counterpart
and 100 with no edit. For 86*9 the counts were 167/340, 114 and 10.
Letting the inputs meet at the read gave 293 and 298. Which subsequent
layers need both inputs? What part of the apparent dependence on the
background comes from the zero point of the operand tables?

Keep the selected right heads, all left heads and each background. Let
A be the vector at the query heads just before the output projection
at the equals sign. The earlier full condition gives A+L(n)+R(b).
The independent table entries for the two roles were A+L(n) and
A+R(b), the reference A. Use the same three inputs (Anchor). Also
use a new reference A+mean(L)+mean(R), with left and right deviations
centered at their means (Mean). In the new calculation the other
side thus always has its mean value, never an operand tied to a target
equation. The average is uniform over all 90 left inputs and 9 right
digits. The two parameterizations have identical sums in float32.
Round to bfloat16 only when providing an input to the attention output
projection. The target joint control at the early read is identical
in both designs.

Propagate the three separate inputs through every block from the read
to the end, with no other changes. At each block compute the following
merges at the equals sign, giving the result to the entire remaining
network. All queries before the equals sign remain those of the fixed
background. Use no other inputs, no arithmetic answers and no tuning.
Use the exact same rule for assembling changes as in the first test
for the additive, gate and up, and preactivation comparisons. Verify
the original counts and logits at M20 and M17 respectively.

* Merge before M by adding both pre-normalization changes to the
  reference residual and applying the actual MLP including RMSNorm.
* Merge after M by adding the two changes to the skip and write.
* Add the mixed term C at M to this sum, as in the earlier study.
* Instead use the summed gate preactivation and up vector and apply
  SiLU followed by multiplication. Use the previous rounding rule.
* Add to the independent skip and write the sum of **all** similarly
  computed mixed terms up to and including M. These terms only travel
  through additive skip connections. No operand-dependent adjustment
  to the next term is made.
* For additive and gate times up also compute the direct first digit
  with all further writes fixed at the constant reference.

Score on all prior panels. For the centered design measure the same
398 three-digit cases under both backgrounds, as neither table uses
the other input from the background. Report leading-digit gains/losses
from restoring C and the effect of postponing a pre-MLP merge by one
block. Emphasize the preselected M20 and M17. All other layer contrasts
are exploratory and multiple comparisons are expected.
