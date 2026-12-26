# Can a fixed rule transfer to a different prompt?

The channel interventions in TEST.md selected the same channels across
prompts but refreshed all the response functions for each prefix. They
also used a value from the new equation during generation. We have
seen the Qwen2.5 results including the 84 shared channels for the
high-variance control. This study asks how much of that result survives
with the functions frozen and no use of the new equation.

## Inputs and outcomes

* Fix all input tables, selected channels and activation estimates to the
  original demonstrations and the 24*5 background. Reuse the two small
  checkpoints and the same ordered head pairs and layer ranges.
* Evaluate the original demonstrations, the fresh demonstrations and a
  new notation. In the latter change every multiplication sign in the
  fresh examples and target prompts to the Unicode multiplication sign.
  Keep other text unchanged. Require single-token digits and equals sign.
* Decode all 200 earlier directed contrasts and the 659 additional
  unordered pairs in both directions. The additional set previously
  contributed first-digit results. Now score exact greedy products with
  newline. The panels share equations, but no unordered contrast.
  Report both panels and both clean-correct and unfiltered denominators.
  Compare across formats again on common clean-correct contrasts.
  Resample left inputs for descriptive paired intervals.
* Avoid conditioning on interventional success in the primary summary.
  The panels exclude demonstrated equations
  or their left tens. Verify that no target is demonstrated.
  This is an exploratory study on recurring equations.

## Interventions

Always keep right queries and other heads at their ordinary outputs
for the same generated history. Include ordinary and alternative
prompts, a sham, and a natural head transfer from the new prompt for
reference. The target run is for scoring and the natural control only.
All remaining changes use a fixed table indexed by multiplier. It is
the average before the read over 29 other left operands, obtained with
the original demonstrations. Keep the attention patterns of each
recipient. Change just the two heads. Supply the mean read at all
answer queries (Read), later queries alone (Later), or the equals sign
alone (Initial). The same generated tokens feed every branch and its
own synchronized control. Different edited branches may diverge.

For the following conditions use Read unless indicated. Intervene only
on the indicated MLP inputs to the down projections at the equals sign.
Use the 128 channels selected by the mixed score (S), the 128 with
largest activation variance matched by layer (V), their intersection,
S minus V, V minus S and their union. The two differences match by
layer size. For each set do all of the following.

* Hold these channels at their ordinary activation.
* Give Later the activations from Read in these channels.
* Supply Later the ordinary activations plus the frozen formula in
  these channels. Also test the additive prediction.
* In addition for S and V, use the length-matched additive estimate,
  the reflected left input 109-n and only the centered mixed part.
  Test just the centered mixed part removed from the true response
  in Read (freeze the selected activations to their Read values minus
  that quantity). For comparison remove only the additive part, remove
  twice the centered mixed part, and remove the entire prediction.
  Removing a prediction can overcorrect or create inconsistent states.
  This diagnostic tests agreement with a forecast, without estimating
  a natural indirect effect.

For S also give the ordinary activations plus the forecast at E with
no later change, and compare to changing only the final or all earlier
layers in Later. Include identity controls at the value, head and
channel level. Record the actual channel displacement in Read and
the predicted additive and mixed parts. Compare them directly in the
activation space, by layer and on the whole set. Do not fit any
scaling, alignment, or predictive function on the new inputs.
