# Following an answer from the operands to the newline

This is a deliberately small, partial reconstruction of **Qwen2.5-0.5B**. It includes two ways to approximate the MLPs and produce a whole digit string on a CPU. Both need Python 3.10 or newer and NumPy. They work offline without a model library, downloaded checkpoint, product table or correct answer prefix.

If you have the original checkpoint, the optional [four-read calculation](UPPER_CPU.md) runs all channels in the eight upper blocks using NumPy. It reproduces 445 of the 539 test products, compared with 199 for the first approximation below. It lets you switch the digit available to H7 at each prediction.

## One example

With the original checkpoint, try the [split determined by the two output matrices](COMMON.md) on a CPU. Run `python share.py 34 6 3` to compare an ordinary question, a changed multiplier and changes to the two heads separately and together. Common keeps only the part of the change to which the two heads contribute identically per unit of attention. Remainder removes that part. Opposite uses a different subspace, in which the two heads make equal and opposite contributions. Matched length rescales a component to the length of the full two-head change at each query. Min gap is the smallest score gap between the two leading tokens up to the first newline. The calculation generates up to four tokens. A token outside the digits and newline is shown by its ID.

The [search across all blocks](CUTSET.md) reads the left input from a prefix ending at the multiplication sign. It takes the multiplier separately from averages over development questions. Try `python cutset.py 34 6 --plan b4` with the original weights. Omit the plan to give the calculation access to both sources everywhere. The [stability check](SELECTION_STABILITY.md) describes the comparison across prefixes and resampled left numbers.

The [constant prompt test](CHAIN.md) uses the checkpoint directly. Try `python chain.py 34 6 --plan p95 --trace` to send the digits through a selected set of eight reads while the model sees the fixed question 24 times 5.

You can also run the [full model and the causal interventions](FROM_WEIGHTS.md) from the original checkpoint in NumPy. Use `python from_weights.py 34 6 68 3` for a test with two ways to make 204 or `python from_weights.py 38 8 2 6 --timing` to delay the edit across attention. The following examples use the smaller calculations.

Run from the directory containing this file.

```sh
python decode.py 34 6 --trace
python decode.py 34 3 --trace
python decode.py 34 3 --remove 7R --trace
python decode.py 34 6 --remove 7R --trace
python decode.py 34 3 --file data/decoder_new.npz --trace
python decode.py 34 6 --add-h8 --omit-mlp 20
python decode.py 30 4 --hold-3533 --no-correction
```

The first trace gives `204\n`. It chooses 2, then 0, then 4, then a newline. Each step shows the two leading tokens and their score difference, the norms of the block 16 head changes before output projection, the size of the M20 write and channel 3533 of M22. The head changes are measured against the calculation with mean input entries. Their size alone cannot establish what information they carry. Head and block indices start at zero.

The second trace is an error. With only the multiplier changed, this program says `112\n` instead of `102\n`. With the second set of demonstrations it gets 102. Removing 7R makes the two original traces both end in `172\n` because that read is the only path from the right operand enabled by default. You can also enable the H8 input, hold a whole MLP at its position mean, hold a single channel, or turn off the fitted correction.

## Check the panel

```sh
OPENBLAS_NUM_THREADS=1 python verify.py
```

This regenerates every token on the 539 test equations under both prompts and checks six conditions for the fitted decoder and nine for the derivative decoder. The program accepts 10 through 99 on the left and 1 through 9 on the right. We exclude the tens used for development (2, 5 and 8) and the demonstration 67 times 5. Every digit and the newline must be correct. No eligibility filter is applied. The verifier computes the answers outside the decoder to score the generations. The test equations have also been studied in earlier experiments.

| Change | Original | New |
|---|---:|---:|
| 1,024 selected nonlinear channels | 199 | 219 |
| Remove the linear correction | 155 | 152 |
| Remove the multiplier read | 12 | 11 |
| Allow H8 to read the multiplier as well | 224 | 244 |
| Replace M20 by its step mean | 30 | 24 |
| Hold M22 channel 3533 at its step mean | 182 | 200 |

## What the calculation retains

- Four input reads at block 16. H11 reads the tens and units of the left operand. H10 reads the units. The units position can depend on the entire left number. H7 reads a mean key and value indexed only by the right operand. A position and history table supplies the background state for every string of up to three generated digits. This table is averaged over the same development prompts for every history.
- Six later attention heads. They are H12 in block 18, H3 in block 19 and H0, H3, H4, H6 in block 22. They use fixed prompt keys and values before the equals sign. From the equals sign onwards they compute live attention. Other heads supply average writes by position.
- In each block from 16 through 23, 128 channels selected using pivoted QR on responses from 261 development equations. Their input weights, gates and up projections come from the checkpoint. A linear correction predicts some of the omitted channels' contribution to the output. The channel count describes the number of nonlinear responses per query. The residual still has 896 coordinates. This is an approximation with fitted output weights.
- Eleven readout rows. The program greedily selects one of ten digits or a newline at each step, for at most four predictions. We checked the full-vocabulary choices separately. Processing after a newline is ignored.

The larger reconstruction with the same inputs, six later heads and all 38,912 MLP channels gives 392 and 381 correct products on these prompts. The intact model gives 512 and 517. The approximation is useful for studying certain paths and their failures. It does not recover the complete algorithm. The full project contains the extraction, fit, ranking comparisons, raw generations, unrestricted-vocabulary check, independent numerical checks and additional interventions.

## Alternative using the dense derivatives

Run the same exercise with the linear part of every MLP response calculated directly from its weights. This version uses a different set of 128 channels per block to supply nonlinear responses. It has no fitted correction. For each step and MLP, it applies an 896 by 896 matrix derived from all channels and adds the selected nonlinear responses, centered on the development set. The input to this calculation is the normalized residual. Attention softmaxes, normalizations and free generation remain nonlinear even with all MLP remainders disabled.

```sh
python nonlinear.py 34 6 --trace
python nonlinear.py 34 6 --new --add-h8
python nonlinear.py 34 6 --part linear
python nonlinear.py 34 6 --part cross
python nonlinear.py 34 6 --part gate
python nonlinear.py 34 6 --linearize 20
python nonlinear.py 34 6 --omit-mlp 20
```

This trace prints the norm of the nonlinear part of each write. Neither norm nor rank determines a channel's causal role. The program gives the wrong answer 216 for 34 × 6 with the original prefix. In the following table every success requires all digits and the newline on the same panel of 539. The derivative matrices in the portable release use half precision for storage and double precision for computation. The full project also compares this release with double-precision matrices.

| Change to the derivative version | Original | New |
| --- | ---: | ---: |
| All 1,024 selected nonlinear responses | 213 | 202 |
| Retain only the dense linear response | 11 | 10 |
| Add only gate curvature | 13 | 12 |
| Add only the product of gate and up changes | 91 | 81 |
| Remove the H7 input | 17 | 15 |
| Also change H8 | 235 | 222 |
| Hold M20 at the step mean | 42 | 30 |
| Linearize M20 | 67 | 60 |
| Linearize just M22 channel 3533 | 212 | 199 |

In this version, linearizing a channel preserves its first-order response. The earlier decoder's hold operation removes more than that. See [the derivative calculation](NONLINEAR.md) for the formulas and selection rule.

The three weight files are derived from [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987). See the accompanying license and attribution in `licenses/` in the standalone package or `../licenses/` in the full project. The files are specific to the two prefixes. The stored history, query and operand tables change with the demonstrations. The selected MLP weights and fitted corrections are shared.
