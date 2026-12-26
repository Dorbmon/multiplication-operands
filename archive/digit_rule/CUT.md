# Which part of the early change reaches the final MLP?

In Qwen2.5-0.5B on the first 200 and additional 1,318 substitutions
with the original prefix, supplying predictions at layers 16 through
19 did better than supplying through layer 20. We also saw the first
200 results with fresh examples. The additional contrasts with fresh
examples and with the multiplication sign were incomplete when we
designed this study. Treat all results as exploratory.

Reuse all prompts, contrasts, later head reads and the same 128
channels of TRANSPORT.md. Do not change positions other than E within
the MLPs or bypass the need for the later reads. Use the observed
complete predictions with the newline as the primary outcome. Use
both directions in the new panel. Compare paired changes under
resampling of left inputs. Include the unfiltered sample.

## Control for the point of insertion

In the 83 selected early channels (8, 7, 28 and 40) give the estimate,
the additive term, its length-adjusted version, the reflected left
input, or just the centered term. Also measure the centered part with
its sign reversed, and the change measured in Read. Let M20 run in
all cases. Compare to the full prediction at the same 83 channels
plus the 45 selected channels in M20. Compare changes successively
ending at each of M16, M17, M18 and M19. Check the effect of holding
all the earlier selected channels under Read.

## Response of M20

Call the early prediction with M20 live Early. Hold its response at
M20 to the ordinary one, for just the 45 chosen channels, their
complement or all channels. Conversely copy only the M20 response
from Early into Later at those same sites. A separate test copies
the actual response of the 45 channels in Read after giving Early
at the preceding layers. This can reveal whether the source of the
M20 response matters when the early predictions are supplied.

## Add the predicted residual directly

Compute D by summing each down projection on the 83 predicted
changes, in float32. The MLP output is linear in these channel
activations. Give Later this residual change at E after M19, with no
earlier interventions at E. Independently give it just before M20
after the attention skip. Separate the latter change into the version
seen only by the normalized MLP input and the version seen only by
the skip. Keep the change and the receiving MLP in distinct branches.
Check an algebraic identity by recombining the two before the actual
MLP addition. Also add the change after M20, recording any rounding
effect. Compare these paths with the same calculation for the additive
term, an additive vector normalized to the length of D, the centered
term by itself, and a reflected left operand. Finally test D in a
recipient without later reads. All other activations are allowed to
respond normally to these changes.

This direct sum is a prediction for the residual. Altering the
earlier selected channels can also affect other channels and later
attention outputs. Comparing the direct sum to the sequential
interventions tests whether such feedback is needed for this edit.
