# Can later MLPs be reduced as well?

In SUFFIX.md, holding all upper attention outputs at their reference in
the first Qwen3.5 example setting gave 377 of 398 leading digits correct.
This matches the number with the upper attention responses restored. The
two runs agreed on 388 of the 398 decisions. In Qwen2.5 the gain from
the upper layers was smaller and sometimes negative. After observing those
results and the first Qwen2.5 results in INSIDE.md, we ask if a small set
of upper channels reproduces that behavior. This is an explanatory follow-up.

## Fixed tests before choosing any later channels

Reuse the 128 channels, 108 input changes, four backgrounds and arithmetic
cases of PLAN.md. Keep attention above the operand read fixed. Use
continuous displacements, with the actual checkpoint weights in double
precision in the main tests. The reference calculation propagates the
first 128 channels through **all** later MLPs. We will also test the
linearization of this entire upper calculation at the mean read. In
that case it suffices to replace the final digit map in the original
program. There is no change to the first 128 channels.

Rank upper channels on the 30 development left operands crossed with
nine right operands in the original 24*5 setting. Neither integer
products nor digit labels enter this calculation. Freeze the resulting
indices across the other three backgrounds, separately per checkpoint.

For each of the 270 inputs, compute the ten centered digit scores
through the upper MLPs. For a channel k in layer i, define its score
influence vector to be the actual activation displacement at that
channel times the derivative of the ten scores with respect to the
activation. Include the entire upper path in this derivative. Sum
the squared length of that vector over all 270 inputs. This measures
the local sensitivity to shrinking the channel change toward zero.
Check the directional derivative independently by numerical differences.
The derivative supplies a ranking only. After choosing a mask, evaluate
it without linearization. Excluding a channel means its activation
is held at its reference and all other selected channels respond.

Use 256 additional channels as the primary mask for each model. Also
measure 8, 16, 32, 64, 128, 512, 1024 and 2048, and compare to 256
chosen by activation variance, by the direct digit score ignoring
mediated paths, or at random (five sets matched by layer). In a second
control use the same layer counts and select by variance within each
layer. For an interruption test allow all upper channels except the
256 to respond. Compare this to withholding a matched random set.
Test the loss when freezing each upper MLP in the selected set.

## Executable calculation and assessment

For the 128 + 256 channels use the same Gram and projection reduction as
in PLAN.md. Verify the result in double precision against an independent
calculation in the full residual space for all 810 cases. Include the
linearized readout of the unrestricted upper MLPs and an unmodified
readout for comparison. Measure fractional recovery of the digit scores
of the unrestricted upper MLPs. Assess agreement on 398 three-digit
products with this calculation and with the actual model under the
attention clamp in SUFFIX.md. Also report accuracy on the 141 shorter
test problems. All standalone scores choose among ten digits.

Compare intact and additive versions of the lower calculation with
the same selected upper channels. Also linearize the upper calculation
within the small circuit and test the effect of omitting products
of gate and up changes or keeping normalization denominators fixed
above or below the boundary separately. Cut the direct first to last
connection among the original 128 channels and test other restrictions
as in PLAN.md. A contribution to first-digit prediction does not
establish a complete circuit for multiplication.
