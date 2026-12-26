# Inside the first digit

This companion to *How Language Models Read and Combine the Operands of Multiplication* runs three fixed, interpretable first-digit calculations. They use separate inputs for a number from 10 through 99 and a multiplier from 1 through 9. The saved parameters include no joint answer table. The programs predict one candidate among ten digits. They make errors.

## Start here

Use Python 3 and NumPy. No model downloads, GPU or network are required to run the programs once NumPy is installed. The package was tested with Python 3.13 and NumPy 2.5.3. Run these commands in the extracted folder.

```sh
python trace.py 30 7
python trace.py 34 6 --model q25
python trace.py 95 7
python verify.py
```

In the full research archive, run the same commands from the project root with the prefix `portable/` on the two script names.

The default uses the Qwen3.5-0.8B parameters with the original demonstrations and the smaller fixed background.

* On 30 × 7 the program chooses 2 over 1 by about 0.486 score units. Removing the direct effect of M15 on M17 changes the choice to 1. Removing just the contribution of M15 channel 365 at M17 also flips the choice. Each removal keeps the residual skip and the indirect path via M16 available. All remaining selected channels respond to their new inputs.
* On 34 × 6 the Qwen2.5-0.5B calculation chooses 2. Adding the two separate input responses before the later MLPs changes the choice to 1.
* On 95 × 7 the default calculation chooses 5. The correct first digit of 665 is 6. This is a restricted calculation and its errors are its own.

The first part of the trace sums direct contributions to the final score gap. An early activation may have a tiny direct contribution and still affect the answer through another layer. The second part recomputes the outcome after cutting connections. Single-cut effects can interact and need not sum to the effect of cutting all of them.

Choose `--model q25` or `--model q35s`, `--prompt original` or `--prompt fresh`, and `--anchor small` or `--anchor large`. The backgrounds are 24 × 5 and 86 × 9, respectively. In each case the two operand reads in that fixed prompt are set to their means before computing the changes selected by the input numbers. The original demonstrations are 23 × 4 and 67 × 5. The fresh set uses 13 × 6, 25 × 7 and 82 × 4.

## Three different calculations

| Command | What it computes |
| --- | --- |
| `python digit_rule/predict.py 37 9 --model q25 --scores` | A sum of additive terms and 128 interactions from separate input runs. Only the Python standard library is needed. Try `--channels 0` to omit the interactions. |
| `python compact/program.py compact/data/q25_original_small.npz 37 9` | The selected 128 channels computed from the operands with their actual weight connections. The input and activation changes have 236 coordinates. |
| `python compact/late.py compact/data/late_q35s_original_small.npz 30 7` | The same computation with an additional 256 channels in the later MLPs. It has 492 coordinates. Try `--fold` for the tangent of the complete later MLP computation at the reference. |

For a channel in a gated MLP, the activation is SiLU of the gate input multiplied by the up projection. The first calculation uses the two cross-products of the separately measured gate and up changes. The other programs recompute the normalization, gate, up projection and product at each layer in sequence. All attention updates after the input reads stay fixed. The final projection ranks ten centered digit scores. They are not calibrated probabilities.

Qwen2.5 uses block 16 heads 7 and 8 for the right read, selected channels in M16 to M20 and additional channels in M21 to M23. Qwen3.5 uses block 15 heads 0 and 3, M15 to M17 and M18 to M23. Indices start at zero. The left read uses both digit positions and all heads. The late selection uses only changes in digit scores and their derivatives on development left operands. It needs no answer labels.

## Check the results

`verify.py` checks SHA-256 hashes in this standalone package and evaluates the programs on all 810 possible inputs. The check uses integer multiplication only to evaluate the predictions. It compares the counts below for every setting. The 398 three-digit and 141 two-digit test products use left tens 1, 3, 4, 6, 7 and 9, excluding the original demonstration 67 × 5. The 128- and 384-channel results in the table use the sequential calculations. Add combines the two single-input displacements before the selected upper MLPs. Short uses the entire 384-channel program.

| Model | Examples | Background | 128 of 398 | 384 of 398 | Add of 398 | Short of 141 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2.5 | Original | 24 × 5 | 198 | 212 | 48 | 77 |
| 2.5 | Original | 86 × 9 | 242 | 229 | 79 | 83 |
| 2.5 | Fresh | 24 × 5 | 229 | 229 | 90 | 83 |
| 2.5 | Fresh | 86 × 9 | 233 | 235 | 110 | 67 |
| 3.5 | Original | 24 × 5 | 167 | 367 | 127 | 101 |
| 3.5 | Original | 86 × 9 | 251 | 379 | 154 | 112 |
| 3.5 | Fresh | 24 × 5 | 171 | 384 | 153 | 101 |
| 3.5 | Fresh | 86 × 9 | 252 | 381 | 165 | 121 |

The separate table rule has a different baseline and different inputs at each layer. On the original small background it gives 301 first digits in Qwen2.5 and 159 in Qwen3.5, compared with 124 and 111 with its interactions disabled. The higher or lower accuracy of one approximation does not establish which internal computation the intact model uses. The paper reports the separate, in-model tests.

## Files and attribution

The only numerical inputs are two compressed rule files in `digit_rule/` and sixteen arrays in `compact/data/` for the two other calculations. Every parameter file names its source checkpoint. See the source notices and licenses in `licenses/README.md` in the standalone package or `../licenses/README.md` in the full project. The full companion archive also contains the intervention records, extraction programs and scripts for regenerating the paper's tables.
