# Can a small calibration predict the actual change?

The predicted displacement from the 24*5 reference overstates the size
of the change in ordinary multiplication for Qwen2.5. Its aggregate
squared error can exceed the energy of the actual displacement even
though giving it to the model often restores the correct digit. We saw
all three Qwen2.5 results and the first Qwen3.5 substitution results
before specifying these checks. Use both small models, the ordinary
equation panel in NATIVE.md and the three corresponding settings in
TRANSPORT.md. Keep the original channel order and the prediction P
from NATIVE.md, which estimates the change from Mean to Live.

## Scales learned on ordinary equations

Use only the 270 equations with development left tens and the original
prefix. Regress the actual Live minus Mean change in the 128 selected
channels on the predicted change with no intercept. Use one scalar
per model, one per layer, one per channel, or two per layer for the
additive and centered terms A and C. Each fit uses least squares in
the space of activations without digit labels. Independently fit A
alone by layer. As a control allow arbitrary additive effects of each
multiplier learned separately per channel on the same ordinary examples.
Evaluate these settings with no revisions on the other left inputs and
other prompt formats. Also evaluate, with **no calibration**, the same
formula centered in multiplier by subtracting its mean over all nine
multipliers for each left input. This removes a potential error if the
measured mean input does not act like an average of nine outputs.

## Geometry and decisions

* Compare the squared errors of the original predictions and their
  calibrated versions on all three panels. Evaluate both in raw
  activations and after the actual down projections, individual and
  summed over layers. Record cosine and norm ratios. Account for the
  model's bfloat16 down weights. Examine a fixed ten-digit readout
  of the change as well. This last norm weights coordinates according
  to the approximate digit rule, without running the rest of the model.
* Apply the calibrated response in place of P in the ordinary
  equations. Compare to H7,H8 or the Qwen3.5 pair receiving the
  actual input, to Mean and to uncalibrated P. Also include the
  underlying mixed and additive controls. Test the layer calibration
  in particular against a fit scaling each of its terms independently,
  the additive estimate made the same length by layer, and reversing
  the left input only in the mixed response.
* Repeat on substitution directions, testing channel geometry. For a
  substitution from b to d calculate the prediction by differencing
  the two fitted changes for the same left input. No scalar is
  chosen using substitution data. Compare head outputs and outcomes
  using actual substitutions as in TRANSPORT.md. To limit computation
  score the first token only in the calibration study.
* Evaluate all statistical comparisons on matched examples from the
  same forward batch. As a check of numerical sensitivity, replicate
  the unmodified and other shared conditions of NATIVE.md in a forward
  batch with 90 rows for each full batch, matching the earlier grid
  of ordinary equations in recent/natural.py. Report any discrepancies
  in predictions relative to both. Test all 810 equations in each
  format without choosing which results to release.

The analytic scale may change response geometry and behavior in
different ways. Even in the case of good prediction and restoration
it is an approximation fitted to the measured changes.

The earlier grid used a fixed suffix of digits 1 and 2 after E, which
changes kernel shapes despite causal masking. Use that suffix in the
90-row replication for both formats with an asterisk and the × format.
Only the state at E is scored. No suffix depends on any answer.
Keep the original target-free run in the main comparison.
