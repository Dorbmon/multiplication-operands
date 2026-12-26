# Counting the number when the next token can be punctuation

In the five-task scan a correct candidate requires the canonical
sequence of number tokens and a newline. In Granite 4.2 many of
the four-digit products are followed by a question mark. The
first inspection also found three instances of a predicted first
number token with a different boundary from the canonical one.
Those observations prompted these checks. We keep the original
number-plus-newline scores throughout.

1. For all eleven checkpoints, score the number tokens alone on
   all 99 contrasts in each of the five tasks. Compute eligibility
   and the effect of the previously selected multiplication site
   under each rule. A token prefix can be the beginning of another
   number. This is a diagnostic.
2. For both Granite checkpoints, start again at the bare mixed
   prompt with the two-digit multiplier. Decode five tokens freely
   in every branch, including when the segmentation differs from
   the canonical one. Save the first five tokens and their decoded
   strings including special tokens. Report three scores. Require
   the usual number and newline tokens. Then require the exact
   visible decimal string up to and including a newline. Finally
   accept the exact visible decimal string followed by any non-digit.
   No leading spaces, signs, extra digits or text preceding the
   number qualify. Report the following character itself.
3. Apply the originally chosen changes at block 34 before and after
   the block, at all value reads, at the pair alone and with M34
   restored. Score both clean prompts, an identity and a sham. For
   interventions that need a reference, generate a separate copy of
   the original input following the same answer tokens. Compare the
   canonical score with the candidate computation including possible
   batch differences. Score all ordinary errors, unchanged products,
   correct numerals and exact answers under each definition.
