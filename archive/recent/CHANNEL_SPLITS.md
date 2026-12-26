# What is learned from the requests used to assign channels?

The first results of [learning the assignments](LEARNED_CHANNELS.md)
in Qwen2.5 show a large drop from development to test. The former
counts currently use supplied histories and a choice of ten digits.
The latter use the entire vocabulary and a required newline, on
questions with previously unseen tens digits of the left number.
Here we vary these two aspects separately. This is a follow-up on
the same data, specified after seeing both Qwen2.5 test summaries
and before the following fits and tests.

## Two scores

Keep the original demonstrations and Qwen2.5. Evaluate the saved
binary fits with both rules and all three seeds. Require a free
answer through the newline on all 382 training directions. On all
672 test directions measure each digit given the correct previous
ones and a choice of ten, as in training. Repeat free generation
and check against the earlier answers. In a deterministic model
with the same vocabulary, getting every digit right under supplied
histories implies generating the correct three digits freely. The
only intended differences for complete number accuracy are thus
the vocabulary and the required newline. Compute the first position
at which each free generation fails. Track the tens prediction
even on questions where the first digit is wrong.

## Change the holdout

Repeat the binary fits from scratch with the same objective,
382 training directions, 192 steps, seeds 760 to 762, both rules
and the same prototypes. Resample training contrasts from all 527
unordered three-number combinations in the earlier study. The
prediction set remains exactly the 672 original test directions.
For each of the new fits the count of training combinations for
each left tens digit from 2 through 9 is respectively 12, 15, 28,
21, 20, 36, 36, 23. Include both directions. Preserve as many
distinct left operands as possible under the stated restrictions.
The same rows are used for all seeds and both rules. The codebook
of multiplier inputs is unchanged. These exclusions pertain to
learning the masks, not to pretraining or the codebook.

* Hold out the left operand n using four folds, balancing counts
  within each left tens digit. In this test a is familiar, n is new.
* Hold out the unordered pair of multipliers for this particular
  n, using four folds within left operands. Every n now appears in
  training but never with this pair in either direction. Count how
  often each endpoint occurs separately in the training triples.
* Fit eight times, each time excluding one multiplier digit from
  both slots, from 2 through 9. Test each triple using the fit
  excluding its original multiplier and again using the fit
  excluding its new multiplier. One never occurs in any eligible
  request since all products have three digits.

Use the original test contrasts for every comparison, pooling one
out-of-fold prediction per row. Compare getting both requested
hybrids under free generation, changing the tens digit on both,
and producing the answers of the competing decomposition. Report
eligible counts and unfiltered counts. Check the saved fits and
ordinary calculations in each batch. Pair each score with that of
the same seed trained with the original left-tens exclusion and
with the other new exclusions. Resample left operands, keeping
both directions and both conditions together. Because models share
training examples the intervals describe variation over this
panel conditional on the fitted masks.

If only the easier holdouts improve, the learned changes depend
on familiar parts of the requests. No assignment here is trained
to explain ordinary activation patterns. Even strong generalization
would identify an intervention that can issue a pair of requests,
leaving open how ordinary multiplication is implemented.
