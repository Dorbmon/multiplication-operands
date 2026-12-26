# Does M20 combine previously separate inputs or transmit an earlier interaction?

## Scope chosen before running the experiment

The H8 competition test gives the leading example for this question.
We know that H8 can read both operands and the net effect of its own
attention interaction is small. We also know the previous gated MLP
results and the propagation tests on Qwen2.5-0.5B. These are reused
arithmetic cases. We are adding a joint test of where the interaction
is introduced, after earlier single-site interventions. We use the
word interaction for a mixed finite difference in the network.
A large mixed term need not be the numerical product or even useful.

## Four trajectories and a recurrence

Use the seven reads in COMPETITION.md. At all prediction queries in
block 16 supply T and U to heads 11 and 8, U also to 10, R to 7 and
8. Use real donors at these positions only and change both keys and
values. Call the four branches B (no supplies), L (only left), R
(only right) and J (both). Each changes the same recipient. The
fourth ordinary equation is only for checking correctness. Run float32
with the math attention backend and no TF32. The first prediction
sees no generated answer prefix.

At E, after block 16 attention, every later attention or MLP sublayer
computes a function f of its input residual x. All its past keys and
values are the same across branches. Include its input normalization.
For any activation write a+ = aL + aR - aB. Let h be the difference
of a candidate residual from x+. Define

    s = f(x+) - (f(xL) + f(xR) - f(xB))
    D(h) = f(x+ + h) - f(x+)
    h_next = h + s + D(h).

Source s measures the departure from additivity when the layer starts
with a purely additive change of inputs. Response D vanishes for zero
incoming interaction. It includes any additional nonlinearity due to
the incoming h. These are exact algebraic terms for this specified
reference. This separation depends on the chosen reference and does
not assign unique causal responsibility.

The first h comes only from competition in H8, up to rounding. Test
ten binary switches for introducing s at E. Switch H8 controls this
initial h. There is one switch for each MLP from M16 to M23 and one
for the attention outputs of blocks 17 to 23 together. Keep D live.
All switches off gives the additive final residual. All on gives J.
Check both endpoints and the intermediate residuals against the
original calculation. Evaluate all 1,024 settings, including the
full-vocabulary first prediction and target margin over the strongest
other decimal digit. No later true tokens enter this calculation.

## Choice of a smaller set

Use all 335 rectangles with both left tens in 2, 5 and 8, one
orientation per rectangle after deterministic shuffling. No end of
an equation is selected by its outcome. For each mask measure
the number of correct first digits retained from J and the average
margin improvement above the all-off setting over all development
inputs. Choose the smallest mask meeting 95% of both the J successes
and the J margin improvement. The margin criterion can be negative
when there is no positive change, in which case use J's margin as
the threshold. Break ties by larger mean margin then by lower mask.
Also evaluate 90% and 99% and the highest mean margin singleton.
Keep these choices on the original 200 test rectangles and the other
918 with fresh demonstrations. Score every mask on both sets, and
show the effects of introducing each source averaged over all orders
with equal order weights. Test leading accuracy with all four
ordinary answers correct as well as unfiltered results.

## Generation and controls

Run selected interventions only at E. All subsequent predictions read
both operands through the seven connections. Always use the actual
generated history and predict the terminating newline. Repeat the all,
none, selected, singleton and omit-one-source settings. Compare
removing D at each stage (preserving its s and the skip) with removing
s instead. Also remove both, or remove D everywhere. In a separate
test keep only the gate times up cross term as local MLP source, or
only the gate-curvature or normalization term in the decomposition
in interaction_details.tex. Test the complement of each. Retain the
other non-MLP sources in these comparisons. Repeat the cross-only
test with these other sources switched off, and remove the local
cross term only at M20. These are substitutions inside the model,
including responses to previous changes. They use no learned proxy
for a product. Report paired gains and losses, absolute denominators,
agreement with the unrestricted change and sensitivity to resampling
the original left inputs. Inspect a concrete retained case as well
as counterexamples to sufficiency. Do not infer an absence of
partial products from any negative result.
