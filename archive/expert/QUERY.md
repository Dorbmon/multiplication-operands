# Does moving the same MLP intervention one token later help?

In the [four-answer test](COLUMNS.md), replacing the M20 write at E
in Qwen2.5 gave 15 of the 588 requested digit combinations under the
original demonstrations and 11 under the other demonstrations. The
present test was designed after seeing both outcomes. We ask whether
M20 can be more effective at the actual query for the tens digit.
We also test whether bringing the multiplier in only at the later
query for the units can preserve an independently imposed tens digit.

Use the identical 147 groups and both sets of demonstrations. Define
H as the position of the generated hundreds token, T as the position
of the generated tens token. Give no answer tokens to the model.
Each branch generates four tokens greedily through the entire vocabulary.
The primary contrast changes only which query receives the M20 write,
E or H. In each case substitute the write from the actual donor run
on its own generated prefix. Keep the recipient residual skip.
The read setting uses H7 and H8 at block 16 from E onward as before.

For a direct test at the units query compare activating both heads
only at T, activating H7 or H8 alone at T and activating both everywhere
except T. Make this comparison with the M20 change at H and also with
an explicit copying control. That control writes the donor state at H
after the final block. It must reproduce the donor prediction for the
tens. It cannot affect any later query except via the chosen token.
This provides a direct measure of what the later multiplier read can
do in a conflicting textual context. Require equality of the E and H
scores for b and d whenever their only read difference is at T.

For context compare every single MLP write at H in blocks 16 through
23, the writes from 16 through 20, the writes from 21 through 23 and
all eight together. Also test the whole H state after block 20, heads
0,4,6 of attention 22, and M22 channel 3533 alone. These comparisons
are exploratory. Keep the same four-answer criterion, alternative
predictions, unfiltered and eligible groups and paired bootstrap by
recipient left input as in the first test. Do not select a new primary
test using these additional results.
