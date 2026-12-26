# Assigning an arbitrary digit to two sites in Qwen4

We designed this diagnostic after the matched-source and rank-seven
experiments on the original prompts. Both used a change from the
actual target equation in at least one of the two sites on the
main comparisons. Could a pair of class means change the output
to a requested digit even when no such equation exists? And is
agreement between the two changes reflected in logit margins or
only in the decision of the readout?

Freeze the 213 development equations and the two sites in DISENTANGLE.md.
Using the original demonstrations only, form conditional means of
the M32 expert 135 activation at the equals sign and the A38 value
before convolution at the preceding position by leading digit.
Use all eight digits even though the last is supported by just one
example. Apply the same eight pairs under both demonstration settings.
We will also report the conclusions excluding that class.

Use all 398 three-digit products on the six test tens, without
selection on correctness. For each prompt, independently set each
site to any of the eight means, or leave it alone. Intervene at
the same destinations as before. No state before the equals sign
is altered. Check the unedited predictions and scores against the
original archive. No example from a test tens digit is used to
estimate a mean. These edits ask the network to output a requested
digit. They do not predict the answer to a multiplication.

For each of 398 x 7 changes from the original first digit f to an
arbitrary other digit g, test each site alone and both. Also compare
sending f to one site or sending two different new digits g and h.
In conflict trials count each of the two requested digits, the
original digit and any other outcome. Average over all six choices
for h. For a sensitivity check separate assignments that are
mathematically impossible given the recipient's left operand n.
This means no right digit d from 1 through 9 satisfies
floor(nd/100) = g. All test targets are in 1 through 8. The
distinction applies only to three-digit products.

When both sites are changed, predict the ten digit logits by the
sum of the logits with just one site changed at a time minus the
original logits. Measure and compare the actual and additive
preferences of g over f. Report the factorial interaction and the
difference between the measured and predicted winning digits in the
ten-digit choice. This distinguishes a threshold effect in the
decision from an interaction already visible in the scores.
Summarize sensitivity by resampling the 58 whole left operands.
Repeat comparisons with an alternative anchoring at the two means
for f. Retain failures. Record both full vocabulary and digit scores.

## A stricter check after the first analysis

The planned exclusion makes the requested digit impossible in the
hundreds place. It might still be a valid first digit of a two-digit
answer. After seeing the original assignment results, we enumerated
the set of leading digits of n times 1 through 9 without any length
requirement. Of the 1,188 impossible hundreds assignments, 818 are
also impossible as leading digits of a shorter answer. Repeat the
analysis on these 818 and also exclude changes to and from digit 8
in a separate sensitivity check. These filters are exploratory.
