# Do the same connections matter inside the model?

The reduced computation under a fixed input in PLAN.md can transfer
information through the first MLP and the intervening layers. In
Qwen2.5 with the original smaller anchor, cutting the edge from M16
to M20 reduces the count of successful digit predictions. We saw this
result and the previous Qwen2.5 and Qwen3.5 leading-digit interventions
before specifying this follow-up.

Take the same 128 channels, without reselecting. Run each of the two
checkpoints on the entire ordinary grid of 810 cases as in NATIVE.md
and the 1,518 substitutions of TRANSPORT.md. Use the same three prompt
settings, a fixed suffix 12 after E to match CALIBRATE.md, and the
full-vocabulary first prediction only. The primary panels are again
398 three-digit products and 1,318 substitutions, unfiltered.

For ordinary inputs the starting point is the computation with the mean
of all nine digit codes at the two heads. Restore the real value of b
there. For substitutions start with an ordinary input and change the
same two heads to the stored value at d. Use recipient queries and
keys throughout the initial read and restore the unchosen heads at E
and all other queries. Compare the resulting base and changed answers to
the corresponding earlier records. Hold no other paths unless specified.

## Restrict paths

1. Let the 128 channels respond while setting the remaining MLP
   activations at E from the first read through M20 or M17 to the base
   values. Hold attention updates after the read through this same
   range at the base values. Let the upper layers respond freely. Also
   evaluate the direct path with upper writes fixed. Compare to using
   all MLP channels, the matched variance or shared set, or a random
   matched set. Measure the role of the restored attention updates and
   the two heads separately.
2. Repeat omitting individual MLP responses, retaining only the
   endpoint MLPs, or holding all the selected activations while
   everything else responds. To cut the edge from the first MLP to
   the last subtract only the actual difference of that MLP's
   write from the input to the last MLP's normalization. Preserve
   the residual skip, other MLP responses and indirect paths through
   them. Cut all preceding MLPs at the last in the same way.
3. In a relay condition remove the initial attention change from the
   residual after the first MLP, so that further computation can use
   the change only via this MLP. In the two-MLP condition further
   freeze all intermediate responses and test the direct edge again.
   To avoid rounding artifacts in this narrow path explicitly supply
   only the difference in MLP outputs on the unmodified residual.
4. For the primary restricted calculation, inject the change computed
   in unrounded residual coordinates from the actual attention
   difference and the weight matrices of the 128 channels. This is
   the conditional analogue of PLAN.md. Preserve the base prompt and
   evaluate the live upper layers. Also compare the treatment that
   uses the reference denominator of every RMS normalization, or
   drops the product of the changes in gate and up activations. The
   full calculation and each approximation see only the unmodified
   receiving states and the two-head change.

The base side can carry a lot of information about the joint equation.
Use fidelity to the changed predictions as well as digit accuracy and
changes to the selected activations. A conditional causal effect
inside a restricted path does not establish that the intact model
uses that path exclusively.
