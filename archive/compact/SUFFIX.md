# Where does the rest of the leading digit calculation occur?

In the first two Qwen3.5 settings of PLAN.md, the reduced calculation
with later writes fixed predicted 167 and 251 of 398 leading digits
correctly. The same residual entering the remaining six blocks produced
377 and 389 correct choices. That gap could reflect either extraction
of an existing interaction or further interaction of the two inputs.

Apply the same tests in both checkpoints and all four backgrounds.
Feed the predicted change in the residual from the reduced calculation
to the frozen checkpoint after M20 or M17 as before. Include the
following variants of the predicted change.

* The sum of the changes computed separately with each input varied,
  the measured interaction alone, and the additive version rescaled
  per equation to the length of the full change.
* The initial read alone, left only, right only and either of the two
  right heads at its mean. Remove the direct path from the first MLP
  to the last. Remove all effects of earlier MLPs on the last. Allow
  the right input to affect only the first MLP and to propagate from
  its output. Compare the full calculation to the endpoint MLPs only.
* Suppress the product of activation changes, hold the denominator at
  its reference or take the derivative through all normalized steps.
* Compute each remaining block in order for the full, summed, left,
  right and reference inputs. At each step use only the current
  change in residual with the true remaining reference updates held
  fixed. Compare with the additive response of the remaining network
  (left + right - reference). For the full change, freeze each later
  attention and each later MLP separately at the reference. Repeat
  those interventions for the initial additive prediction.
* For a final sufficiency check, keep all attention after the
  reduced circuit at its reference and allow all later MLPs to
  respond, or only one of them. Measure performance and agreement
  with the unrestricted continuation of the computation.

This is a leading-token analysis. Use all 810 equations for consistency
checks and the same held-out 398 plus 141 for primary and secondary
evaluation, including equal-product pairs. Only the full-vocabulary
choice counts. No threshold or channel mask is fitted in the suffix.
