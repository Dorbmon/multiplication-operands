# Can two independent prefix calculations reproduce an answer?

The constant question in decoder/CHAIN.md still influenced the output
when all 42 digit reads in block 16 could change. Here we ask whether
the cost is incurred by admitting a digit only through the first MLP,
by restricting its availability in depth, or by keeping the left
operand out of the multiplier's context. These questions follow the
observed four-read and eight-read results. The grid is reused. We
specify the comparisons here before running them.

## Two independent inputs

Use Qwen2.5-0.5B in float32 with math attention and TF32 disabled. Use
both sets of examples, both constant questions and every one of the
539 test equations with no filtering. In each constant question,
prepare two independent prefix computations.

* The left input is n followed by the multiplication sign. Its
  ordinary branch stops there, before any multiplier. T and U denote
  the two digits. O denotes the sign.
* The right input is the constant left number, the sign and b. Its
  only output is the cache at the position of b, denoted R. It is
  computed once per digit, without access to the requested n.

The answer stream has only the fixed question. Replace designated
cache entries and generate freely from the equals sign through four
queries using the full vocabulary. In a second construction introduce
each digit only at the input of M0 in the corresponding prefix, as in
the NumPy constant-question test. Retain all direct embedding skips
from the fixed question. Thus a given change has the same two sources
of variation as before, location of entry and location of the read.

## Depth comparison

For T and U together, and independently for R, select any subset of
three groups of blocks. These are 0 through 15, 16 alone, and 17
through 23. Give all heads in those blocks access to the appropriate
entries, with keys and values from the same source. Evaluate all 64
subsets and attribute changes in complete success by averaging over
all orders of adding the six inputs. Compare both operand connections
at 16 alone against giving all left entries and the right only at
16, or all right entries and the left only at 16. Repeat with
both operands available in all layers and in every layer except 16.
Measure dependence on each block separately, as a single omission
from all and a single addition to block 16. Include all blocks even
when an intervention has little effect.

## Context controls

The primary switches leave O unchanged. Compare changing O alone
together with R, or allowing O as well as both digits, across all
layers. For the full-digit prompt only, compare libraries with R
from the actual joint prefix. This explicit control uses the whole
equation and is excluded from claims of independent input supply.
All entries of the same joint prefix must give the ordinary answer.
Also compare a direct native forward, the recorded NumPy ordinary
run and the NumPy block 16 intervention at all 42 connections.
Retain and count disagreements. A successful answer does not imply
the path survived unchanged. Compare exact agreement with ordinary
generation including shared errors, and correct answers reproduced
under both constant questions. The test cannot identify a unique
minimal circuit.
