# Can we independently set the tens and units of one answer?

We designed this after examining the 215 matched Qwen4 donor trials.
Donors sharing only the requested tens in that study retained 205
answers after the reads. Sharing only the requested units retained
12. In the separate second-token experiment we have seen the original
results over all 512 switch settings, including the importance of
X37 and the selection of mask 122. We have yet to see these new
four-answer results. All indices start at zero.

## Four predictions with one fixed question

Start with the 150 unordered b,d pairs for a shared left input n
whose products have the same hundreds and different tens and units.
Use b < d. Pick donor left inputs m and r differing in just their
tens and multiply both by the same digit e distinct from b and d.
Their products differ in just their tens. All four equations have
the same hundreds. Require four different product tens. The common
donor units digit differs from both recipient units digits. Avoid
zero as that donor units digit, avoid sharing either left digit in
place with n, and exclude demonstrations from both prompt settings.

For donor u in {m,r} and read v in {b,d}, predict

    10 floor(u e / 10) + ((n v) mod 10).

Reject pairs where any of these four three-digit integers is a product
of n, m or r with any multiplier from 1 through 9. Sample one admissible
pair per request uniformly, using the seed in columns_plan.py. All 147
eligible groups and both prompts are fixed before the new model runs.
The recipient stays n times b with no answer given. The questions
n times d, m times e and r times e are each supplied to separate
ordinary runs. Nothing in a target comes from an actual question
with that answer. Unlike a test of partial products, this asks whether
two interventions can control different digits of a single response.

## Sources

For v=b keep the reads unchanged. For v=d give H7,H8 at block 16
in Qwen2.5 the value from n times d at R. In Qwen4 use heads
9,10,12,13 at 27 and all at 31 as in the matched experiment. Change
only queries from E onwards. Restore all other heads at the first
site using a parallel copy with identical history. Keep every key,
query and residual at R. In Qwen4 at 31 the incoming E position can
already reflect the block 27 change.

For each read take the donor's M20 write at E in Qwen2.5, or the
donor's input to expert 135 of M32 at E in Qwen4. In the latter
retain recipient routing, weights, all other experts and shared
response. Also test the whole M32 write. Only the original E
activations can be used from the two donor branches.

## Routes from E

Full lets this intervention propagate freely. The other routes start
again from the recipient with the same read setting. They selectively
allow information from the changed E to reach the hundreds position H,
which predicts the tens. This preserves every first-token prediction.
At a block entrance substitute the E state from Full only for the
update at H. Use exactly the history generated so far by the branch.
At each later block keep the new H state and all its consequences.
No other position in that block gets the changed E state directly.

* All permits this at every block after M20 or M32.
* Core permits only H0,H4,H6 at block 22 for Qwen2.5. In Qwen4
  permit only the four X switches from mask 122, blocks 34,36,37,38.
  This test uses no convolution edit.
* Other permits exactly the remaining opportunities. In Qwen2.5
  this includes every other head of block 22.
* One permits the entire block 22 or just block 37, respectively.

Each single-block transfer uses a synchronized branch, with ordinary
E for the read setting, at all nonreceiving positions. Run an identity
control using the current E at every such opportunity. Check equal
states where branches must agree, intact ordinary predictions and
full-vocabulary greedy selection. No target tokens are inputs.

## Scoring

Count the predicted split outputs through newline, both read
settings for one donor, both donors for one read, and all four
together. Compare with the donor product, the recipient product
under the requested read, the original product, and n times e.
Check the first two tokens separately. On one answer these include
the whole donor prefix. The two read settings should share that
prefix while exchanging only the units.

Report all groups. Also require all four ordinary products correct
as an eligibility condition, and separately require a correct read
of d without changing the donor input. Our primary comparison is
the split prediction on All versus Full and Core versus Other.
Give the paired changes on all four outputs together and on the
individual outputs. Resample whole recipient left inputs with 10,000
bootstrap draws for descriptive intervals. Keep the settings for
the fresh demonstrations unchanged. Repeated recipients, small
digits and prior selection preclude treating this as an independent
test of an algorithm for arbitrary multiplication.
