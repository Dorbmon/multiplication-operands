# Building a first digit where two single-input computations meet

The split tables in separate/ often reproduce the effects of exchanging
a local interaction. Ordinary recipient states there contain the operands.
Here **no layer sees both requested values together** before the specified
merge. We use a common background, single-position table lookups, a
specified multiplication of two vectors, a linear sum and the intact
remaining layers. Compare that suffix to a direct unembedding that
also freezes every later write. This follow-up uses exploratory sites
and familiar inputs. The primary target is the **first token**, never
the whole integer.

## Source tables and independent branches

Reuse the two development prompts 24*5= and 86*9= with either the
original two or alternate three demonstrations. The left value table at
the chosen softmax block comes from the two digits before any operator.
The right table averages each multiplier in 29 development contexts.
In Qwen2.5-0.5B read the left table in every head of block 16, separately
read the right through H7,H8. Repeat with just H7, just H8, everyone
else and all right heads. Also restrict left reads to H10,H11 for one
test. In Qwen3.5-0.8B use block 15, H0,H3, with the same variations
on the right (excluding the small left group). The head pairs were
chosen in earlier scans. Use a single query at the equals sign. The
combined read before the merge is a positive control with access to both
table entries. There is also an ordinary unedited run on the real prompts.

Let M be M20 and M17 respectively. The background run supplies the skip
x, activated gate g, up projection u, write y and every residual at all
positions before the equals sign. A run using only the left table at the
read changes x,g,u,y by L. Using only the right changes them by R.
These differences depend on one operand apiece. The main test gives
the suffix the following residual at the equals sign just after M.

    x + Lx + Rx + y + Ly + Ry + W(Lg Ru + Rg Lu)

Here W is the down matrix, and juxtaposition inside W is multiplication
coordinate by coordinate. The mixed term is the only dependence on
both inputs until this residual enters the next block. Also try (1)
the additive expression without the mixed term, (2) matching its norm,
(3) reversing it, (4) using just one of its two terms, (5) using the
sum of preactivations, applying SiLU, then multiplying by the summed
up vector, (6) fixing the residual skip and (7) fixing the MLP write.
Use the actual gate and up parameters on the normalized MLP input in
float32. Add changes to the ordinary writes to retain rounding there.

## Removing only the interaction

A change measured relative to one anchor can include main effects.
For this reason a second test subtracts only the doubly centered mixed
term. Center Lg and Lu across all 90 left rows and Rg and Ru across
the nine right rows. Use all inputs with no output labels. This is the
exact two-factor interaction over the full grid in these synthetic
writes. Remove it, reverse it, match the length of the remaining
additive change or use the centered interaction for another multiplier
(cyclic shift). Also test the best rank 1,2,4,8,16,32 projections of
these doubly centered writes by mean squared error, and the single
vector least-squares fit proportional to (n-54.5)(b-5), before and after
matching the length on every individual row. Only the matched variants
can import magnitude information from the component they replace.
None of these fits use product labels. They are descriptive fits
over the whole operand grid and do not establish out-of-grid behavior.

Check internal equalities and run the ordinary full-vocabulary readout.
Count first digits for all 539 cases, for 398 three-digit problems and
after excluding the multiplier in the background prompt. For the latter
set the correct first digit is the hundreds digit and both operands
are different from the anchor. Do not select for correct endpoints.
Report the same contrast across prompts with the group of heads
fixed. Include the case where the direct readout sees no later
response, using the final background residual plus the proposed change
in float32 before bfloat16 normalization and unembedding.
