# How Language Models Read and Combine the Operands of Multiplication

The [article and supplement](main.pdf) begin with two equations that have the same answer. Both 34 × 6 and 68 × 3 give 204. Replacing a particular read from the second equation in the first makes Qwen2.5-0.5B produce 102. That is the prediction of 34 × 3. Copying 204 cannot explain it.

The main question is what can be transferred across computations. In the tested settings we find much stronger evidence for a reusable multiplier read than for transplanting an isolated answer into a partial-product role. A failure to transfer a partial product leaves its possible role inside the model open.

The [reading edition](reader.pdf) summarizes the extended analysis. The [technical archive](main.pdf) contains full protocols, controls, and additional experiments. Its section and page numbers are internal to the archive.

## Additional results

All block and head numbers start at zero. These are different tests with different denominators.

| Question | Result | What the comparison holds fixed |
| --- | --- | --- |
| Does head 7 read the right operand? | In Qwen2.5-0.5B, head 7 gives 1,535 of 2,204 exact substitutions, head 8 gives three and both give 2,048. | Only the specified heads receive the changed value from the multiplier. The recipient retains its attention weights at that read. |
| Why does block 16 matter? | Moving the intervention from just before attention to just after it drops paired successes from 99 of 153 to zero. Providing the two earlier reads restores 94. | The residual change comes from the same block 15 states at both times. For each of two donors the recipient must use that donor’s multiplier. |
| How does the read affect block 20? | Passing only the direct attention change to M20 gives zero of 2,164 products. Removing just that contribution from its changed input leaves 1,919. | A parallel computation sees the same generated tokens. This separates the direct path from changes made along the way. |
| How does M20 affect the tens digit? | In [263 matched changes](trace_details.tex), passing the response of M22 channel 3533 alone raises exact products from 210 to 238. Passing the entire response to three heads gives 256. | H7 and H8 keep reading the new multiplier. Both runs generate the same correct hundreds digit, and the target requires two new digits. Only heads 0, 4 and 6 in block 22 can read the changed state at the equals sign, only at the tens step. |
| Can this one channel set the digit independently? | With the original operands still in place the channel favors the donor tens digit in both directions on 5,915 of 8,570 pairs. No pair swaps both predictions. With other demonstrations the counts are 6,097 of 8,942 and again zero. | We [exchange M20 writes](order_details.tex) within one hundreds interval. The larger product has a larger left input and smaller multiplier, or vice versa. |
| Does the last MLP change which digits are possible? | Searching 608 activations gives 151 and 143 two-way swaps. In 94 pairs per layout, [no scalar on the direct path](envelope_details.tex) could produce at least one of the requested digits. Allowing M23 to respond recovers 94 and 87, attention alone zero in both. | Direct holds both final writes fixed. For the comparison with M23 or attention alone, the same scalar must work with the full last block. This is an exploratory search that knows the target. |
| Does head 8 read both operands? | With four other reads changed, supplying the left input, the right input or both to head 8 gives 250, 288 or 497 new products on 661 eligible cases. Adding its two individual effects gives 495. | Each donor supplies only one side of the multiplication. We never supply the run that has both new operands. See the [attention calculation](competition_details.tex). |
| Can the operands reach the answer independently? | With a mean background block 16 alone gives 483 of 539 products, all blocks except 16 give 11 and four reads give 442. Over 261 actual backgrounds the counts average 399.6, 2.6 and 184.0. | The left prefix stops before the multiplier. Each right input averages that digit over 29 development left numbers. All 539 inputs count in [each background](neutral_details.tex). |
| Are high products predictive? | The [product fit](factorizations_details.tex) gives 234 complete answers on 320 held-out equations at M20, against 143 with additive terms alone. [Canceling all answer-only codes](balance_details.tex) in the correction leaves 133. | Each fit excludes both orders of the left tens and multiplier across all units digits. A lookup table storing the numerical answer also admits this decomposition. |
| How strong is the evidence for a reusable partial product? | With two constructions of the same partial-product change, only one of 275 pairs succeeds in both directions by both routes at the chosen depth. With different examples it is zero of 292. | The calculations use each run's generated history. Searching all depths finds two exceptions shared across layouts. This tests a particular additive decomposition. |
| Can changing one digit interfere with the next? | In Qwen4, resetting an earlier MLP intervention after the tens raises exact combinations from 112 to 383 of 588, and from 131 to 398 with new examples. | Both runs have identical first two predictions. Restoring a consistent history improves control of the third token. Just 15 of 147 input groups give all four requested combinations in both layouts. |
| What recurs across models? | In thirteen checkpoints the sharpest drop and strongest single value read occur in the same block within each model. The block is 16 in Qwen2.5-0.5B, 22 in Qwen2.5-1.5B, 15 or 19 in Qwen3.5, 27 in Qwen4 and 34 in Gemma 4 and both Granite models. | Block selection uses the same 54 development contrasts. The individual heads and the paths used to predict later digits can differ. |

The [timing comparison](tables/series_main.tex) lists the six Qwen and Gemma checkpoints. The [tokenization comparison](whole_details.tex) covers SmolLM2, SmolLM3, OLMo 2 and the [additional Granite test](whole/GRANITE.md). The [two forecasts](geometry/PREDICTIONS.md) from output weights both missed in [further Qwen tests](forecast_details.tex). Thirteen checkpoints from five families enter the common scan. The original 20-recipient chat study has its own prompts and checkpoints. Multiple directions, contexts and backgrounds can involve the same arithmetic facts.

## Read or run an example

* Open the [offline explorer](explorer/evidence.html) in a browser. Each view links the aggregate counts to individual recorded predictions.
  * **Where inputs interact** lets you switch each local interaction on and off in Qwen2.5 and both Granite models. The switches report the next token. The table checks the complete number and newline.
  * **Independent inputs** shows the result when the left number and right digit arrive from separate prefixes. Change the blocks allowed to see those inputs, then switch to **Earlier reads** to separate the ways the lower blocks can affect block 16. Both fixed questions must produce the requested product.
  * In **Eight reads in block 16** try all 256 subsets. Compare the original and new demonstration sets and the questions correct under both. The three best reads for local approximation and the three best for exact answers differ.
  * In **An impossible digit** choose which blocks receive a change from the equals sign. The second-token comparison covers all 512 settings of nine switches.
  * In **Setting two answer digits** compare two donors and two multipliers for one question. Switch between scoring individual answers and requiring all four together.
  * In **Four operand reads** choose 3 or 6 independently for H7 at each prediction and compare CPU and GPU outputs. In **Every block** move through the layer scans for thirteen checkpoints.
  * **Changing the output map** compares H11 at its own attention weight and at the combined weight of H7 and H8. **Eight directions at M20** shows the resulting products when restricting a change to the learned subspace. **A withheld factorization** compares predictions with and without an answer-related correction.
  * In **From M20 to the tens digit** start at 41 × 5 and change the multiplier to 7. Try **None** and **Channel only**. The answer changes from 227 to 287 while the first digit stays the same. The table gives exact products for the whole selected group.
  * In **Can one channel set the tens?** start at 44 × 4. With both outputs in block 23 fixed, choosing 3 would require an increase of at least 40.00 and at most 28.89 in channel 3533. Try the activation from 51 × 6 and allow the final MLP to respond. This experiment scores only the second token.
  * **Two donors, one product** shows paired completions and lets you select all eligible partial-product hits after the block. **Same first digit** compares full answers when the products share the hundreds digit. **Paths to the units digit** compares routes to a single prediction after matching the first two tokens.
  * In **Two reads on 918 more** compare Qwen3.5-4B and 9B-Base at the initial example, row 225. Only one of them reaches 79 × 9 = 711 after reading both operands twice. **Words from another model** tests the values of number words when the source sees no equation.
* Use the [first-digit programs](portable/README.md) to trace or interrupt a calculation with parameters from Qwen2.5-0.5B or Qwen3.5-0.8B.
* Use the [whole-answer decoder](decoder/README.md) to follow four successive predictions in a reduced Qwen2.5-0.5B computation. It can fail even when the full model succeeds.
* With the original Qwen2.5-0.5B weights, run the [four-read calculation in NumPy](decoder/UPPER_CPU.md). Set the multiplier available to H7 separately at each query. This calculation keeps all eight upper MLPs and needs no GPU.
* To repeat the causal edits starting at the prompt, use [all 24 blocks in NumPy](decoder/FROM_WEIGHTS.md). For example, `python decoder/from_weights.py 34 6 68 3` compares two equations with the same answer, then changes head reads and MLP inputs as the model generates.
* In the [fixed-question test](decoder/CHAIN.md), the prompt can stay at 24 × 5 while the requested digits enter through the first MLP. Compare four reads with the [eight chosen by projected writes](decoder/SELECTION.md).
* Compare the usual answer, a single amplified read and two unamplified reads under [the same restrictions on downstream activity](decoder/RANGES.md).

These examples need Python and NumPy. Run the commands from the project root.

```sh
python portable/trace.py 30 7
python portable/trace.py 34 6 --model q25
python decoder/decode.py 34 6 --trace
python decoder/decode.py 34 6 --remove 7R --trace
python decoder/nonlinear.py 34 6 --linearize 20 --trace
```

The alternative whole-answer calculation in [nonlinear.py](decoder/nonlinear.py) uses the original MLP derivatives. The first-digit programs and the whole-answer decoder have different inputs and different objectives. They contain selected parameters, measured quantities and fitted approximations. They do not contain a table of correct products. See [checkpoint licenses and attribution](licenses/README.md).

## Find the evidence

All blocks, attention heads, channels and experts are numbered from zero. In the text, R means the last digit of the multiplier in the ordinary format. E means the equals sign. A16 and M16 denote the attention and MLP operations in block 16. Scores for the first digit and scores requiring the entire answer are different outcomes.

| Question | Starting points |
| --- | --- |
| How did the original equal-product experiment work? | [Design](experiment.tex), [findings](findings.tex), [controls](appendix.tex), [extended panels](extension.tex) |
| Why is the transition between blocks 15 and 16 sharp? | [Main tests](mechanism.tex), [circuit methods](mechanism_details.tex), [interventions](circuit/), [replay from three digit embeddings](decoder/CHAIN.md), [choosing eight reads](decoder/SELECTION.md), [independent prefixes](circuit/PARTITION.md), [how earlier reads help](circuit/ACCESS.md) |
| Does head 7 carry the right operand? What does head 8 add? | [Head comparisons](direction_details.tex), [early layers](early_details.tex), [operators](routing_details.tex), [projections](factor_split_details.tex), [other numerals](generalization/NOTATION.md), [combining three digit values](generalization/STEPS.md), [longer equations](generalization/ACROSS.md), [multiplying by one](generalization/IDENTITY.md), [changing only the key](generalization/KEY.md), [five sources at block 16](generalization/FACTORS.md), [the query–key interaction](generalization/DOT.md), [earlier recurrence](generalization/RECURRENT.md) |
| Do H7 and H8 write anything in common? | [Decomposition using the two output matrices](decoder/COMMON.md), [changing attention weight and value separately](direction_details.tex), [changing the two heads in separate combinations](dial_details.tex) |
| Can one find the operand reads without correct answers? | [Local error over 1,344 reads](decoder/CUTSET.md), [selection stability](decoder/SELECTION_STABILITY.md), [all 256 subsets](decoder/EIGHT.md), [real replacement questions](decoder/NEUTRAL.md), [competing earlier reads](circuit/CONFLICT.md), [key and value at two earlier heads](circuit/BEFORE.md) |
| How do writes reach M20 and later predictions? | [Main derivation](arithmetic.tex), [restricted paths](links/), [equation-level calculation](calculator/), [second-token tests](decoder/), [local MLP derivatives](decoder/FOLLOW.md), [local interactions](circuit/SOURCES.md), [which heads supply them](circuit/SENDERS.md), [timing across digits](circuit/TOKEN_SOURCES.md) |
| Could there be a separable partial product or carry? | [Summary](carry.tex), [aligned donors](aligned/DESIGN.md), [the subtracted fact](generalization/BASELINE.md), [learned subspaces](decomposition/DESIGN.md), [equal-answer controls](term_swap/), [explicit subtotals](generalization/SUBTOTAL.md), [bidirectional exchanges](generalization/CUTS.md), [two sources of a subtotal](generalization/CHANNELS.md), [attention to each term](generalization/ARRIVAL.md), [separating operation and arguments](generalization/OPERATION.md), [operation changes at the equals sign](generalization/OPERATOR.md), [repairing a mismatch between the two sites](generalization/COMPATIBILITY.md) |
| Can we change only one term? | [Two constructions from ordinary activations](decoder/AGREEMENT.md), [assigning MLP channels](recent/CHANNEL_ROUTES.md), [learning assignments](recent/LEARNED_CHANNELS.md), [generalization to held-out cases](recent/CHANNEL_SPLITS.md) |
| Which sites recur in more recent checkpoints? | [Series comparison](series_results.tex), [per-block scans](recent/), [how the units digit changes](recent/UNITS.md), [where the digit enters](recent/ENTRY.md), [alternate tokenization](whole/), [Granite timing prediction](whole/GRANITE.md), [Granite MLPs](whole/MIXING.md), [Granite head roles](whole/ROLES.md), [the first non-digit](whole/TERMINATION.md), [prompt changes](generalization/), [assistant turns](generalization/CHAT.md), [which newline matters](generalization/NEWLINE.md), [values from another checkpoint](generalization/BRIDGE.md), [effect of scale](generalization/LEVEL.md), [weight geometry](generalization/AXES.md), [number words from another model](generalization/CROSS_WORDS.md) |
| How do operands interact within a gated MLP? | [Interaction terms](interaction_details.tex), [separate inputs](isolated/), [ranked channels](digit_rule/), [reduced networks](compact/) |
| What changes in Qwen4? | [Expert selection](consensus_details.tex), [shared first digits](expert/OVERLAP.md), [assigning digits](expert/JOINT.md), [last two blocks](expert/MIXED.md), [actual donors](expert/NATURAL.md), [suffix controls](expert/CONTINUATION.md), [second digit](expert/SECOND.md), [restoring the ordinary input after the tens](expert/RESET.md) |
| Which part of a late write reaches later queries? | [Redirecting a read](decoder/REDIRECT.md), [eight directions at M20](decoder/DIGIT_SPACE.md), [visible tokens and later attention](decoder/AFTER_M20.md), [one activation](decoder/TRACE.md), [opposing operand changes](decoder/ORDER.md) |
| What limits the choice of tens digit? | [Testing every recorded value](decoder/ENVELOPE.md), [bounds from the readout](decoder/envelope_report.py), [last attention and MLP separately](decoder/lastpaths.py) |
| How does timing affect a later answer in Qwen4? | [Two operand reads with longer equations](generalization/TWO_READS.md), [resetting the earlier computation](expert/RESET.md), [all 8,192 choices of later inputs](expert/HISTORY.md), [convolution and memory](expert/SIGNALS.md) |
| Do the preferred heads change with the arithmetic operation? | [Granite attention tests](whole/ROLES.md), [matching the answer length and the size of the edit](whole/SAME_WIDTH.md), [Qwen2.5 operator controls](routing_details.tex) |
| Can two edits control different digits? | [Four outputs for one input in Qwen2.5 and Qwen4](expert/COLUMNS.md), [individual paths](columns_details.tex), [moving the write by one query](expert/QUERY.md) |

The [guide](guide.tex) at the beginning of the supplement links to each analysis. The supplement keeps explorations, validation exercises and unsuccessful controls alongside the positive results. The studies were developed sequentially. A development split used in one study does not imply the rest of the paper was designed without seeing those equations.

## Check the central counts in seconds

Run `python audit/core.py` with Python 3.10 or later. The [small independent audit](audit/README.md) uses only the standard library. It reads the recorded token IDs, recomputes layer and head choices from development contrasts in all thirteen checkpoints, scores exact test answers and checks the corresponding table entries. It lists every paired partial-product hit in the cross-series runs. Use `--raw` to keep the cases where the model misses ordinary answers.

Four further checks run with the standard library.

* `python audit/reads.py` repeats the search from head errors, checks every subset of the eight reads and recounts the Qwen4 history reset.
* `python audit/products.py` recounts the partial-product tests, including the two successes found only by searching the layers in both layouts.
* `python audit/writes.py` checks the redirection, activation projections, background tests and reconstructions from the recorded tokens.
* `python audit/history.py` checks the two reads on longer questions in Qwen4, all 8,192 histories and the component tests.

The small ZIP can be made separately with `python scripts/package.py --audit core.zip`. The full archive also includes the inference code and the analysis programs for every experiment.

## Rebuild the numerical results on a CPU

Use Python 3.13 with the packages listed in [analysis.txt](reproducibility/analysis.txt). Installation needs a package source. Once installed, analysis uses the included observations and works offline.

```sh
python -m pip install -r reproducibility/analysis.txt
python reproduce.py
```

The default command verifies [SHA-256 digests](reproducibility/observations.sha256), copies programs and observations to a new temporary directory, hides the GPU and reruns the analysis. It compares the generated JSON summaries, the set of exhibits, LaTeX rows and HTML, and the decompressed standalone rules. LaTeX and HTML comparisons are exact with two exceptions. The sign of a rounded zero in `dial_fits.tex` is ignored, and the two Gram reconstruction errors in the last column of `factors_checks.tex` have absolute tolerance 1e-10. Floating-point summaries use relative tolerance 1e-8 or absolute tolerance 1e-10. The float32 vector norms under `expert/results.json/interaction/rectangle/norms` use relative tolerance 3e-6 across BLAS implementations. Standalone rule coefficients have absolute tolerance 1e-13. Predictions must match for all 810 equations at 0, 32 and 128 channels. All integer counts must agree. It verifies that figure programs produce PDFs. PDF bytes may differ with fonts and metadata. The supplied observations and figures remain intact.

```sh
python reproduce.py --only circuit links
python reproduce.py --only decoder
python reproduce.py --only expert
python reproduce.py --help
```

The optional `--write` flag rebuilds outputs here. Only use `--write --new-observations` to analyze newly generated data in a separate run. It skips the archive hash comparison.

Inference is a separate task. See the [GPU and data guide](reproducibility/README.md) for commands, precise checkpoint identifiers, batch layouts, resources and the distinction between the original archived pilot and later experiments.

## Build the paper

The editable source is [main.tex](main.tex). The supplied tables and vector figures allow a LaTeX build without model downloads or Python. Use pdfLaTeX and BibTeX, or choose pdfLaTeX in Overleaf. With TeX Live, use `latexmk -pdf main.tex`. An equivalent manual build follows.

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

To build the shorter reading edition after the full build, run `python scripts/make_reader.py --full . -o reader.pdf`. Its index gives the full paper's section and page numbers. The source acknowledgment records assistance with the research and manuscript. The bundled ACL style and bibliography files retain their [upstream notices](https://github.com/acl-org/acl-style-files).
