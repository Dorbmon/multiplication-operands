# Why does holding the attention response in block 38 increase transfer?

On the 659 original pairs we observed 537 of 1,318 individual changes
to the other leading digit when exchanging expert 135, and 900 when
the attention update at block 38 was fixed. The attention update in
this layer is a gated delta network. The pre-attention mixing, the
direct gate on its output and the injection gates of the residual
are distinct computations. Resolve these mechanisms before attaching
any interpretation to this suppression. A reduction of sensitivity
to an intervention could arise without any explicit error monitoring.

## Eligible pairs and selection

Reuse both 659-pair tests. Use separate activation exchanges between
development prompts with a shared left operand and different leading
digits to choose heads. Rank the 32 value heads by mean change in
donor minus recipient logit when each response is held at its ordinary
value. For ties prefer lower indices. Use all directed evaluation cases
for scoring and report the count where both endpoints are clean-correct.
Use every head on development and the same ranking for both prompts.
Require every control to reproduce the raw original responses from
the preceding path analysis, including the ten scores. Test the first
digit only.

## Held responses

Use ordinary inputs until the M32 expert change. Hold the attention
update at block 38 fixed, including the four residual injection
scalars, or hold just these scalars. Restore the attention output
alone. Compare the 1,2,4,8,16 top value heads held before the output
matrix, and the same sets alone allowed to respond. Compare their
changes with the total attention response. Hold and allow the following
inputs separately, at the equals sign:

* Each of Q, K and V before convolution.
* The two scalar head controls for decay and update.
* The preactivation for the 128 sigmoid output gates of each value head.
* The residual injection scalars.
* QKV, the pair of scalar controls and the whole delta computation.

The attention result before the output projection must agree exactly
in the common-input and full restoration conditions. All held
quantities refer to the same unedited recipient. Later layers run
normally. Also restore the response to just the input from activated
gate versus the core read in the top value heads.

## The right digit as a second source

The two ordinary histories differ, before the equals sign, at the
rightmost digit only. Replace the information from that token inside
this one attention computation by information from the donor. Require
the residual at the token itself to stay exactly as in the recipient.
Also test switching the attention input at the equals sign to its
ordinary donor value. Test each with the M32 intervention and on
an unedited background. The local convolution spans up to four tokens,
so a change can arrive by two paths. To isolate memory, change only
the convolved Q,K,V and two scalar controls at the multiplier when
computing the recurrence. To isolate the lag through convolution,
change only the resulting Q,K,V at the equals sign. Test the sum using
the native recurrence and verify equality with substituting the source
before convolution while restoring its own output. The output gate
at the equals sign remains live in these tests.

If the multiplier swap has little influence, analyze the internal
restorations without concluding that the attention update verifies
the answer against the input. All reported effects concern this
intervention, including the comparison to an unedited run.
