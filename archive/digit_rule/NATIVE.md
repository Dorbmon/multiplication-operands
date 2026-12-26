# Does the same response support ordinary multiplication?

Earlier tests targeted substitution of a different digit. They left
open whether the proposed calculation accounts for anything in ordinary
predictions. In the first 200 Qwen2.5 substitutions the channels shared
with a variance ranking accounted for nearly all transfers by the full
rule. Supplying the prediction before M20 appeared more effective than
supplying it through M20. The measured scores in ARITHMETIC.md also
showed useful digit accuracy from a quartic response despite a poor fit
to the hidden activations. These observations motivate this follow-up.

## No substitutions or donor answers

Use all 810 ordinary equations in every format of TRANSPORT.md and
in each of the two small models. The primary sample is again the 398
previously used three-digit examples with held-out left tens. Record
the full-vocabulary prediction after the equals sign. No answer tokens,
donor prompts or calculations on the correct answer enter the forward
passes. In the two-digit panel mark fresh demonstrations separately.

At the equals sign compare the intact response (Live) with one where
the value at the right digit in both chosen heads is replaced by a
constant (Mean). This constant is the mean of the nine development
multiplier vectors of the original 24*5 experiment. All other inputs
to this attention calculation stay fixed. Repeat this intervention
in each head separately, in all other heads and in all heads. Include
identity checks for constant and intact activations at every site.
As another control use the ordinary digit from the original table
in place of the constant. The only test of interest here is the first
digit, so no later reads are needed.

## Frozen predictions

Keep all terms of the formula fixed to the original 24*5 background.
Use the ordering frozen in TEST.md, without selecting any additional
channels. For each selected channel let Z0 denote its activation at the
mean input to *both* operand tables, Z(b) its activation with only the
right input varying. Predict Live minus Mean with

    P(n,b) = Z(b) - Z0 + K(n,b).

Here K is the mixed term measured from single-input changes. Call its
double centering as in ARITHMETIC.md C. P-C depends additively on n
and b. Recompute Z0 and Z from the actual normalized inputs to the MLPs.
Verify the single-input changes against the stored extraction.
Save the actual 128 channel activations in both Live and Mean and
check the fit of this prediction without any adjustment, including
after double centering and by layer. Also compare the centered Live
and Mean responses themselves: other channels may carry the right
digit after a targeted replacement.

## Necessity and restoration

At E only, change inputs to the down projections.

* In Mean, restore the observed Live activations (an upper control),
  or give the Mean activations plus P. Also try P-C, its norm-matched
  version per MLP, C alone, the mixed term with 109-n substituted for n,
  and the result using just one of the two directions of K.
* Use only the last MLP, all preceding MLPs or the shared subset of
  channels. Withhold the selected responses in Live by setting them
  to their Mean counterparts. Compare withholding only the shared
  channels, C, P-C or P. Use the untouched Live activation as reference
  when subtracting a prediction. All unspecified channels are live.
* Replace C in P by its development prediction from powers of
  the numeric product, its two lowest Fourier harmonics, the full
  bivariate quartic tensor basis and a reversed-multiplier control.
  These are tests of candidate geometries. They explicitly supply
  mathematical assumptions, so do not treat successes as direct
  evidence for an upstream algorithm. Also test the measured C projected
  onto its first one, two and four right singular directions. The
  latter changes use the held-out left tables without product labels.
* Evaluate all examples without filtering. Compare corrections and
  regressions relative to the same Mean predictions and pairwise
  differences with P-C under resampling of left operands. Report
  preservation of Live outputs including errors. Use identical rules
  across the two models and three prompt settings. Layer splits,
  compression and analytic comparisons are exploratory.
