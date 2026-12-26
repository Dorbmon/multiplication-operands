# Where does the read happen in a chat turn?

After completing the primary format's site scans, test the four
chat checkpoints with digit tokens in the new-model comparison.
Do not treat a base model as chat. We inspected the rendering of
one user message per tokenizer before making this plan. No answers
in this format informed the choice of instruction. This is a test
of one direct-answer chat format, with no worked examples or thinking
request. Both the instruction and the question-to-answer distance
change from the main experiment. This is a test of transfer,
not an isolated causal comparison of format or distance.

## Prompts and outcomes

Use exactly one user message, "Reply with just the integer." followed
by a newline and n*b= with no whitespace. Apply the checkpoint chat
template with the generation prompt and thinking disabled. For Qwen4
use the tokenizer-compat template supplied at the checkpoint. Keep the
tokenized rendering, including Qwen4's system message and Gemma's BOS.
Require the three digits followed immediately by the end of the assistant
turn (<|im_end|> for Qwen and <turn|> for Gemma). Also report three digits
alone. No parsing or cleaning. Use the same directed cases as in the
primary cross-series comparison, keep its development/test distinction,
and show results before and after requiring both ordinary answers correct.
Use full-vocabulary causal prefix scoring for both originals and all
counterfactuals. Outputs after divergence cannot be interpreted as
autonomous generations. Save every input and the first-position digit
logits. Check unmodified repeats, two suffixes at the first prediction
and transfer from the input embedding.

## Depth

At every block, compare replacing R's incoming residual persistently
with changing only the value from R (after convolution in a recurrent
layer). As in the main comparison restore R for a value edit. Report
all layers and the development selections for largest drop and best
value. Inspect ranks in the second split as a diagnostic too. Evaluate
the full-attention site and head pair selected in the plain format
without any chat-specific selection. For Qwen4 additionally include the
four heads and block 31 tested previously. Test individual heads,
their complements to the selected group, and changing every value in
all layers. This targets reuse of a route in a different format.

## Query timing

A single change to the value fed into a full attention layer applies to
all query positions downstream of R. At the site selected in the plain
study, restore head outputs before projection to those in a replayed clean
reference at every position excluded by a specified mask. The reference
sees the same generated history up to possible divergence. Define four
groups, E the equals sign, T the template tokens strictly between the
equals sign and the final prompt token, P that final prompt token
predicting the first digit, and D the three answer digits predicting
the remainder and turn end. Try all 16 subsets. Also test each template
token in T by itself and by excluding that token. Require the empty
mask to match the original and the complete mask to match the separate
value intervention. Count first digits and exact requests separately.
Compare the isolated P and D effects and those of all prompt positions
with and without P. D alone cannot affect the first digit. Summarize
changes using paired resampling of left operands. The four groups do
not intervene on distinct downstream paths, so interactions are possible.

## Correction to the Qwen4 input check

The first Qwen4 pilot stopped because changing the embedding alone did
not reproduce all the target scores. Unlike the other three models,
Qwen4 also supplies input IDs for the n-gram lookup in block 1. We added
two controls before running the full panel. Change the multiplier ID
there alone, then change it along with the input embedding and require
identical predictions and first-query digit scores to the target. Keep
the n-gram IDs fixed in the original depth scan including the embedding
edit. These additional controls do not enter the site selection.
