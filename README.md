# How Language Models Read and Combine the Operands of Multiplication

[Read the paper and appendices](paper/main.pdf) · [Build the manuscript](paper/README.md) · [Reproduce the experiments](archive/reproducibility/README.md)

Both 34 × 6 and 68 × 3 equal 204. When two attention heads in Qwen2.5-0.5B read the multiplier from the second equation while solving the first, the model answers 102. The paper asks what these heads transfer, when they read the input again, and how the model combines the operands.

## Check the results without model weights

Run the following from the repository root with Python 3.10 or later. These checks use only the standard library and the recorded observations.

```sh
cd archive
python audit/core.py
python audit/reads.py
python audit/writes.py
```

| Evidence in the paper | Supporting material |
| --- | --- |
| Moving the intervention across attention | [Table 1](archive/tables/boundary.tex) and [scoring code](archive/audit/core.py) |
| Changing the multiplier in two heads | [Table 2](archive/tables/value.tex) and [intervention details](archive/mechanism_details.tex) |
| Combining operands from separate equations | [Seven reads](archive/competition_details.tex) and [MLP interactions](archive/source_details.tex) |
| Restricting access to the input | [Independent inputs](archive/cutset_details.tex) and [background controls](archive/neutral_details.tex) |
| Locating the read across six models | [Table 3](archive/tables/series_main.tex) and [model selection](archive/series_details.tex) |

## Rebuild the analysis

From `archive/`, use Python 3.13 in a fresh environment.

```sh
python -m pip install -r reproducibility/analysis.txt
python reproduce.py
```

This verifies the archived observations and rebuilds the numerical exhibits in a temporary directory. The factorization analysis checks the original coefficient fingerprint or the verified OpenBLAS Haswell fingerprint, then independently reconstructs prediction errors from the stored Gram matrices. Other BLAS kernels may produce different fingerprints.

The [archive guide](archive/README.md) covers the extended technical report, additional experiments and offline explorer. Its numbering is independent of the paper. For new inference runs, see the [checkpoint and hardware instructions](archive/reproducibility/README.md). Model checkpoints are obtained separately.
