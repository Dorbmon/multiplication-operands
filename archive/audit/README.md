# Recount the main results from token IDs

Run these commands in the extracted directory with Python 3.10 or later.
They use only the standard library. No GPU, internet access, model weights
or package installation is required.

~~~sh
python audit/core.py
python audit/core.py --raw
python audit/core.py --json
python audit/reads.py
python audit/products.py
python audit/writes.py
python audit/history.py
~~~

The separate read audit repeats the selection of input connections
from recorded per-head errors with a standard-library implementation
of the optimization. It checks optimal choices within each block,
across blocks and with the principal multiplier reads disabled.
It computes exact answers, contributions across all orders of adding
eight reads, the two right-read effects and the Qwen4 reset counts
directly from the token records. For reset, Prefix counts individual
requests whose first two digits are correct. Four counts the groups
in which all four desired answers are obtained including newline.

The partial-product audit repeats two checks. In the equal-answer
test, compare subtracting the recipient's own high fact with
subtracting that of a different recipient with the same answer.
Retained counts trials where both donors still give the desired
answer. Via first counts original successes that can also be obtained
by starting an otherwise ordinary answer with the first digit the
edit produced. Then, in the two-route test, require two constructions
to produce both predicted answers including the newlines. The script
chooses a depth from the development observations and separately prints
all pairs that work at a common depth in both test layouts. The latter
is a search over all 25 depths. Split 0 uses ordinary place value.
Split 1 reassigns a ten to the units term.

The write audit reads the raw NumPy integer arrays directly with
Python's binary record reader. It checks the two-head projections,
the redirection of attention changes, held-out factorization fits,
nearby product controls, the split by answer, ordinary questions
with competing backgrounds and the projection at M20. It repeats
the background comparison after removing the three questions shown
in the second prompt, and checks how often the output matches each
repeated question's answer. It also
checks every restored and intact endpoint and the effects of later
reads of the equals sign at a common first token. For the final path
through M22 it recomputes the choice of comparison channels, checks
the sign of each recorded activation change and scores all eight
ways of combining the skip and channel responses. On opposing
operand exchanges it recalculates the two-way digit margins
and the actual predictions separately. It solves the ten score
inequalities using exact fractions of the saved floating-point
coefficients and checks all 608 substitutions as well as the
separate responses of the final attention layer and MLP. It
does not refit the activation spaces.

The history audit checks the 74 longer Qwen4 questions, enumerates
all 8,192 combinations of earlier inputs for each units prediction,
recalculates averages over orders, and checks convolution, memory
and individual head effects. It checks the two endpoints of each
component experiment against the earlier scan.

All five audits use saved observations. To keep this package small
the arrays for the write audit retain token IDs and metadata plus
the four scalar activations used for the M22 direction check
and ten digit scores for the opposing operand comparison. For the
activation sweep it retains the observed values, linear coefficients,
winners and the two leading token IDs under each final-block setting.
For the history audit we omit the logit arrays. The full research
archive includes the original files, checks of the numeric scores
and the programs that produce them.

In the small ZIP, you can verify file integrity with
`sha256sum -c SHA256SUMS` on Linux. The full research package also
contains this script and these observations.

The script computes arithmetic targets and matches recorded tokens through
each terminating token. It loads the manuscript table rows at the end to check the default
counts. The `--raw` command keeps all test cases, including those where
the model gets an ordinary answer wrong. It keeps the development choices
fixed. The JSON output gives the same columns in the same order, with the
partial-product examples as separate arrays.

The observations come from the model experiments in the paper. This
independent implementation checks the scoring and selected comparisons.
It cannot check whether the inference hooks made their intended changes.
The full research package includes inference code, more controls, detailed
checks on the model runs and all other analyses.

## Checkpoints

| Code | Checkpoint |
| --- | --- |
| q25 | Qwen2.5-0.5B |
| q35s | Qwen3.5-0.8B |
| q35m | Qwen3.5-4B |
| q35b | Qwen3.5-9B-Base |
| g4 | Gemma 4 12B IT |
| q4 | Qwen4-35B-A3B |
| sm2 | SmolLM2-1.7B |
| sm3 | SmolLM3-3B |
| olmo | OLMo 2 1B |
| g41 | Granite 4.1 3B Base |
| g42 | Granite 4.2 3B |
| qa | Qwen2.5-1.5B |
| qb | Qwen3.5-2B |

The last two entries have forecasts recorded before testing. The audit
also calculates the weight forecasts from the supplied inner products
using repeated matrix squaring. The full research archive includes the
extraction code. Use the JSON output to see the four forecasts for each
eligible model, in the order of the forecast tables.

Each free run records a checkpoint revision and an encoding of digits
or whole answers. The original Qwen2.5 studies use tokens 15 through 24
for digits and 198 for newline. All layer, head and expert indices start
at zero.

## Layer selection and free substitutions

Start with n times b. Predict n times d for an edit supplying d.
On the 54 development contrasts, a target counts only when matched
at every step under its own causal prefixes, through newline. Use the
ordinary original and alternative products to determine eligibility.
For each checkpoint the program independently recomputes the following
selections.

* Drop is the block where inserting the alternative multiplier state
  loses the most exact answers from one boundary to the next.
* Read is the block with the most successes after changing just the
  value read at the multiplier. Ties use the mean logit gap at the
  first prediction. The program also ranks individual heads there.
* MLP gives the layer with fewest successes when the selected read
  changes and that MLP is held at its original response.

The remaining columns use the 200 test contrasts with different left
operands and **free generation**. Pre and Post supply the alternative
state before or after the selected drop. Best, Pair, Rest and All
refer to changing one value read, the two highest ranked, all others
or all heads together. Clamp adds the selected MLP control to All.
N is the number of test contrasts scored.

## Two donors per recipient

For n = 10a + u, take two donors c times d with the same product p and
different multipliers. The multiplier hypothesis M predicts n times d
for each donor. The partial-product hypothesis P predicts 10p + ub for
both. Count only pairs of correct predictions. Check the original, its
local tens fact a times b, and both donors for eligibility.

Pre or Post adds the donor minus local fact difference immediately
before or after the selected block. Delay puts the early difference
after the block. Stop restores the original value in Pre. Rescue
supplies the changed value for later queries in Delay. Value supplies the early value alone, Donor uses the isolated donor value instead, and Only counts Rescue hits on which neither Value nor Delay gives both multiplier predictions. The listing gives
every Post P hit. A hit alone does not explain how the model obtained
that answer. The first timing experiment in Qwen2.5 used additional
eligibility checks, an earlier batch layout and an attention-only delay.
Its 153 cases and the new run's 152 cases must be scored separately.

## More circuit tests

* In the Qwen2.5 grid, both endpoint products have three digits. Exclude
  development tens digits and demonstrations. Count transfers when
  supplying the changed value to heads 7 and 8 separately and jointly.
  M0 supplies just the first MLP's output at the multiplier. Stop restores
  the named original reads in that condition.
* The 128-channel comparison uses a separate replay. Read changes the
  two heads at all receiving positions. Later excludes the equals query.
  Predict adds predicted MLP writes at that query to Later. Add omits
  the interaction and Scale adjusts the additive prediction's length.
  Original and fresh designate demonstration sets.
* The Qwen4 expert test uses four heads in block 27 and all heads in
  block 31. Hold E restores expert 135's original input in block 32
  at the equals query. Later restores it only at later queries. Hold
  63 and Hold 86 restore the named expert at all queries. Give 135
  inserts the changed input in an otherwise ordinary run. These columns
  count exact transfers. Restoring expert 63 yields 167 in total,
  including 166 of the 180 successes with both sites changed.

### Qwen4 prefix controls

Change repeats that test with causal scoring on the target history.
Same keeps the hundreds digit and changes both remaining digits. First,
Two and Three require successively longer correct prefixes. Original two
counts cases returning to the original prefix. It is defined only when
the hundreds agree, since each second prediction follows the target
hundreds. Kept requires exact hits with the two reads and the intervention.

Matched adds five donors for each recipient, all sharing the hundreds.
Codes 0 to 3 match neither requested suffix digit, just the units, just
the tens or both. Code 4 matches the multiplier and neither suffix digit.
Target is the requested equation itself. Give supplies that donor to
expert 135 at the equals sign in the ordinary run. Replace does so after
the reads. Whole gives the entire donor MLP response in the ordinary
run. Eligibility includes all five donors. The script checks the donor
digit constraints by multiplying the recorded inputs.

### Two digit sources

For n times b, the two read settings keep b or supply d. Take the
other information from m times e or r times e. For each donor use
the first two digits of its product and the units from n times the
chosen multiplier. Check that all four requested strings differ and
none is a product of any of n, m or r with a digit. Score each answer
through the newline. All four requires all four outputs in the same
group. The default panel requires correct outputs on all four ordinary
questions and on the multiplier edit without the donor. Raw includes
all groups. The audit compares both sets of counts to manuscript tables.
The columns studies intervene at the equals sign. The query follow-up
also tests MLP writes and individual reads at later positions.

### Same first digit

Enumerate all 300 test directions where the products share the hundreds
digit but change the other two. Early supplies the changed right
operand through the selected block. Late supplies the equals position
in the subsequent blocks. The state of the prompt is restored at each
block output, keeping the first prediction unchanged.

Both counts exact answers with both changes. Gain counts Both successes
where neither individual change worked. Lost counts Both failures where
an individual change worked. Pairs, Both 2 and Gain 2 count unordered
pairs of equations where both directions qualify, give a Both success
or give a Gain. Match keeps Both successes with identical first two
digits in Late. Old and New count how often Late then produces the old
and desired units token, respectively. A different token is also possible.

### Cross-model values

Read a row by the receiving model. Each comparison uses both the 4B
and the 9B-Base checkpoint of Qwen3.5. Local gives the mean value for
each requested multiplier in the recipient model. Raw uses that of
the other model. Adjust matches mean and scale. Offset cycles the
labels by one after this adjustment. Span and Rest isolate the digit
span and its complement. Pair uses unadjusted values in heads 15 and
11 only. Two supplies adjusted values in blocks 19 and 23. A success
requires the unrestricted argmax at every position to agree with
the requested suffix, including newline. A mismatch ends the test.
This check scores the stored predictions. Reconstructing the vectors
and interventions requires the full package.

These are repeated observations of related arithmetic facts. The counts
are descriptive. Different batches can change both the eligible cases
and the generated answers. Within each section the comparisons share a
batch layout, with the separate runs for the heads and M0 checked to
agree on their common conditions.

### Different multipliers on one input

For each of the four dense Qwen checkpoints, score all 16 development
rules. Keep the rule giving the most examples on which both changes work.
Break ties by the sum of the two individual counts, then by the smaller
integer with its first bit least significant. The test cases
exclude the development left tens digits. For n = 10a + u, starting
multiplier b and requested multiplier d, High requests 10ad + ub
and Low requests 10ab + ud. Both requires both answers with the same
recipient question. Prefix checks the first two tokens. Same requires all
four answers including both ordinary products to have the same hundreds.
1111 scores a fixed rule on the whole test panel. The JSON field
`hybrid_examples` lists every joint hit as [n, b, d].

### Assistant turns

Recheck selection on development prompts and exact test answers with
the checkpoint's turn-ending token in place of a newline. The first
three entries are block numbers from plain questions, then the timing
drop and the selected read on chat questions. The second Plain and Read
columns give transfer counts at those sites. All changes every block.
E changes the read only at the equals sign, T only on template tokens
between E and the final prompt token P. PD includes P and the answer
queries. Skip NL and At NL exclude just the newline after the assistant
role or change only that read. The Qwen4 controls divide the two inputs
to the model into its embedding, the n-gram ID, and both, then count
transfers for four heads at block 27 and for all heads at 27 and 31.

## Checking the full NumPy replay

For each direction or donor the audit compares the first four recorded
CPU token IDs against both GPU references. It checks the original and
alternative products as well as the head, residual, MLP and timing
interventions. Every comparison uses all trials irrespective of the
clean filter. With 14 grid conditions and 11 timing conditions there
are 38,660 sequences, including controls, repeated prompts and errors.
The audit counts shared mistakes individually. It can check the archived
observations without the weights. The separate NumPy program in the
full package is needed to generate the observations anew.

### Scale in the cross-model comparison

The centered values for nine digits in one key and value group form a
table. Length replaces its Frobenius norm by the other model's norm,
keeping the receiving model's directions and mean. Direction replaces
the normalized table alone. Raw transfers all components. Offset
cycles the digit labels. The last two columns double or quadruple
the original centered table within the receiving model. Only block 19
is changed here. The count requires all target tokens through newline.

### Joint replacement

For four equations n × b, m × b, n × d and m × d every column of digits
has four distinct values. Take left and right inputs from the second and
third equations respectively. Test for the fourth answer while editing the
first in block 19 alone, 23 alone or both. Left and Right count the
corresponding separate edits at both sites. Triple requires both single
changes and the joint change to work. The original and extra panels use
different demonstrations.

### Four reads in the upper blocks

Recount the calculations on 539 ordinary equations, including all
failures. Compare the GPU run with the independent NumPy version through
the first newline or the end of the recorded tokens. Same includes
identical errors. Gain and Loss count changes of exact answers from GPU
to CPU. This check does not run the two calculations. The research
archive includes both programs and instructions.

### Units digit

These rows test the third predicted token on a fixed prefix. For Late
give the changed equals state after the main read, and for Split also
give the changed multiplier R through that block. Relay starts from Late
and passes the changed state at the hundreds token between blocks.
Direct starts from Split and restores the Late state at that token.
Only and Omit restrict the early change in Direct to the main read
block or all earlier blocks. The final four columns change a value
read from R just at the units prediction. Head 1 and Head 2 refer to
the order of the **selected** pair in the timing table. Supply each or
both in Late. Undo restores both in Direct.

All uses the 300 supplied prefixes regardless of earlier errors.
Matched requires both ordinary answers, an exact success in Split
and the right first two digits in Late. Old further requires Late
to give the original units. The `--raw` option drops the ordinary
answer condition but keeps the two intervention conditions. The units
experiment uses causal target scoring and a new batch layout.

### English words by recipient

Count products for direct and adjusted English words and the letters
A through I. For the control, check both the actual nine-way rotation
of the adjusted values in each block and the resulting products.
Offset scores the originally requested digit. New uses the digit of
the word actually supplied. Diff excludes rows on which the rotation
restores the starting multiplier. Short counts the wraparound from
nine to one. These answers must terminate after two digits.

### Gate and value interaction in one MLP

The MLP writes W(g × v) with elementwise products. On the four
equations above, use the ordinary computations ("natural") or the
repeated reads at blocks 19 and 23 ("repeat"). Joint leaves the
target MLP intact. Add substitutes the sum of the two single-input
writes minus the starting write. Mix adds C, the two products of the
changes in g from one input and v from the other, passed through W.
No C subtracts it from the joint write. Size then restores the length
of the change from the starting write. Noise subtracts a matched
random vector in place of C. Add noise gives this perturbation to Add.
Scale matches the length of the change in Add to that in Mix. Digit
and Rest add only the part of C in the linear digit readout or its
orthogonal complement respectively. The 918 requests use causal
target prefixes. The 200 free runs use the generated histories.
