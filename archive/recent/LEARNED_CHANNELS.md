# Is the channel assignment the limiting factor?

The label-free assignments in [CHANNEL_ROUTES.md](CHANNEL_ROUTES.md)
gave both hybrids on 10 of 550 and 2 of 556 eligible Qwen2.5 contrasts
with the original and new demonstrations. A split by query alone
gave 21 and 14. We designed this stronger intervention in response.
The plan precedes its optimization and evaluation. The final evaluation
uses a familiar panel. This is a test of a learned intervention's reach.

## Model and signals

Keep exactly the same two choices at each MLP channel, common mean
for all later attention and recurrence inputs and final readout,
and ordinary value difference from the same separate 27-left-operand
grid. The only learned values specify which channels receive the
changed read at which of the three queries. A high mask m and low
mask 1 − m are shared across every input and direction. Each entry
is binary. The weights stay frozen.

Train one mask for each of the two decompositions in the earlier
six-distinct-tens test. One assigns the high term to 10a, the other
to 10(a − 1). With ordinary multiplier b and substitute d, the
respective high changes request 10ad + ub and 10(a − 1)d + (u + 10)b.
Low changes exchange b and d in these expressions. These rules can
be told apart from both ordinary answers and from each other by the
tens digit alone. Each alternative hybrid lies closer to the ordinary
product that shares its units digit and farther from the other one.
The control does not equalize difficulty.

## Fitting

Use all 382 development contrasts, 24 directed contrasts per minibatch,
both requested hybrids, with the original two examples. Keep all
test tens digits out of training. Use seeds 760, 761 and 762 for
Qwen2.5-0.5B and Qwen3.5-0.8B. In all conditions train with the sum
of three digit cross-entropies, averaged over digits and examples.
Use the requested histories for training and restrict the loss to
the ten digits. Save the final assignment after 192 updates, with
no selection by evaluation success. Use Adam with learning rate .08
and betas .9, .98. Start with independent centered normal scores
with standard deviation .1. Pass them through a sigmoid, decreasing
the temperature exponentially from 1 to .2 in 144 steps. Use the
hard decisions with straight-through sigmoid derivatives for the
remaining 48 steps. Also fit a second set with only one scalar per
layer and query, without the final rounding. This provides a direct
comparison to an intervention without channel resolution.

Compare the endpoint logits in the differentiable program with
ordinary frozen-library calculations using all-original or all-changed
reads throughout. Check a directional derivative at continuous
scores against central differences. Training in Qwen3.5 can use
the equivalent within-chunk triangular solve with no incoming
recurrent state. Use the ordinary library for the free tests.

## Success criteria

On the 672 test contrasts use the original prefix and the new prefix
from the unsupervised comparison. Carry out independent, greedy
full-vocabulary tests for both directions of every mask through the
newline. No hybrid answer is supplied in testing. Score each edit
against both arithmetic decompositions. Use ordinary correctness at
both endpoints as the primary filter and include unfiltered counts.
The unit of success is the same contrast yielding both requested
products. Also report correct tens predictions, success under both
prefixes, and agreement of the assignments across seeds.

Apply the learned channel assignments after a matched within-layer
permutation with the seed fixed at 8701, preserving the pattern
across the three positions. Compare replacing each binary assignment
by the layer and query mean. Check the ordinary and full-read controls
against the earlier experiment. Evidence for a channel-specific
intervention should exceed these controls on unseen left operands.
Success of a supervised intervention alone could reflect a new
computation made possible by the editing scheme. It cannot establish
that the unmodified model uses this decomposition.
