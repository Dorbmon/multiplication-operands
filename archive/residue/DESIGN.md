# Tests on the complete last-digit table

The parity and remainder tests here extend the earlier three-source calculation
in circuit/. They use the same unit and multiplier heads selected in that study.
They do not provide an independent test of the choice of heads. The arithmetic
labels have already been used in inspecting the results.

## Which local products close the gap?

After seeing the strong mixed response of M20 to ordinary input changes on the
first digit, test whether its gate and up changes explain the last-digit
interaction in the frozen reconstruction. Use exactly the two backgrounds
and the full 10 by 10 input grid from fixed.py. Include the zero multiplier.
Withhold each combination when computing marginal estimates. Form a row
mean over the other nine multipliers, a column mean over the other nine
units and the mean of the remaining 81 inputs. Predict a response by adding
the first two and subtracting the third. Apply this rule to each of the
eight MLP outputs, their activated gates and their up projections separately.
For each MLP compare the additive write, that write plus the symmetric
cross term from the three marginal gate and up estimates, and the product
of the two separately estimated projections. Also remove the estimated
term from the true local write. Keep each residual skip unchanged.

Two distinct tests apply. Change one write at a time, permitting all later
MLPs to respond, or supply the synthesized output of every MLP together,
so that none uses its native input for this combination. In the latter
test keep the original constant background and the two separate digit
inputs, but use only precomputed marginal estimates for the MLP writes.
Check which cross terms can be removed or restored in this version.
The aim is to identify whether mixed terms from separate digit sources
suffice, and whether any role is localized to M20. The marginal tables are
estimates from other cells in this same restricted calculation. They
contain operand values, computational responses and fixed average
constants. They do not contain labels, trained coefficients or an
activation lookup at the requested pair.
