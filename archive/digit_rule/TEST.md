# Do channels selected for the approximate score have a causal role?

This follow-up was specified after identifying high accuracy for 32 and
128 channels on Qwen2.5-0.5B. Intervene on the same individual channels
in the otherwise intact network. Use the ordering from the original
24*5 demonstration background for all prompts within each checkpoint.
Reuse the 200 natural transfer cases, measuring actual greedy answers,
and the 659 unordered pairs previously used for Qwen4 expert swaps
in both directions, with only the first token scored. Repeat with the
second set of demonstrations. Equations recur throughout the paper.

For n*b=, read the natural value from n*d= through the pair of heads at
the chosen layer, including all queries starting at the equals sign.
Keep the contribution at the right operand's own query unchanged.
All subsequent queries are evaluated with the generated history of
each intervention. For the heads left unchanged use a matched twin
that sees exactly that history with the original multiplier.

In each MLP from the read through the chosen merge layer, at the equals
query only, control individual channels just before the down projection.
Call the ordinary activations A, the activations from the two-head
edit E, and the activations of the branch being evaluated V. A and E at
the equals sign are independent of the later history.

* Hold sets selected channels to A in the edited branch, allowing all
  others to respond. Compare to holding all or holding a matched number
  at random within each MLP (five seeds). Hold channels of just the last
  or penultimate layer and hold only earlier layers. As a control rank
  by activation variance over 30 times 9 complete development prompts,
  ignoring the digit coefficients. Also combine this variance with
  the size of the digit readout vector in that channel. Match layer
  counts to those of the selected set. A channel can appear in both.
* Only sets everything except the selected channels to A in the edited
  branch. The selected channels either see their own current inputs
  or use the values E measured on the unrestricted edited branch.
* Insert starts with no read change at the equals sign. Give the selected
  channels their E values, leaving others free to respond. Also try
  inserting all E values. Apply the two-head edit at every later query
  even in these conditions. The resulting first digit has no direct
  input from the new read outside the stipulated channels.
* Predict the change in the selected activations without the true
  joint computation or the true response E, using the separate tables
  measured on the mean background. Predict for each channel the
  right-only activation difference plus the change in the product of
  the independently measured left and right gate and up changes.
  Compare with the right-only difference, the additive prediction
  including the interaction averaged over development left inputs,
  the mixed term centered on its development mean, the length-matched
  additive prediction, and an estimate with left argument 109-n.
  Use these proposals in Insert in place of E. Separately try them
  in the presence of the two-head edit. Compare 32 and 128 channels,
  plus smaller and larger sets for sensitivity.
* Include identity controls and measure first digits, unchanged
  predictions, exact complete answers with newline for the 200-case
  panel and reciprocal leading-digit hits across the 659 comparisons.
  Include unfiltered as well as clean-correct denominators. Resample
  by left inputs. Results are descriptive for this finite contrast
  set and do not establish that the computation is unique.
