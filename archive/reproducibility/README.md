# Reproducing the experiments

## Choose a scope

| Goal | Command from the archive root | Needs |
| --- | --- | --- |
| Recount the main results from token IDs | `python audit/core.py` | Python 3.10 or newer, standard library |
| Check the search over input reads and the Qwen4 reset | `python audit/reads.py` | Standard library |
| Recount paired partial-product transfers | `python audit/products.py` | Standard library |
| Check competing backgrounds, M20 edits, M22 channel effects and paired digit scores | `python audit/writes.py` | Standard library |
| Check Qwen4 longer inputs, history and component effects | `python audit/history.py` | Standard library |
| Make a small ZIP for those checks | `python scripts/package.py --audit ../checks.zip` | Python, new file path |
| Check saved measurements and rebuild all exhibits | `python reproduce.py` | CPU, [analysis dependencies](analysis.txt) |
| Recalculate one result family | `python reproduce.py --only circuit` | Same CPU environment |
| Trace four source reads with the full upper weights | `python decoder/upper_cpu.py 34 6 --trace` | NumPy and [the local Qwen2.5-0.5B checkpoint](../decoder/UPPER_CPU.md) |
| Recompute all 24 blocks and change H7, H8 or the input to M20 | `python decoder/from_weights.py 34 6 68 3` | NumPy and [the same weights](../decoder/FROM_WEIGHTS.md) |
| Allow only the four selected input reads in all 24 blocks | `python decoder/cutset.py 34 6 --plan b4` | NumPy, Qwen2.5 weights, saved development costs |
| See the ordered GPU commands without running any | `python infer.py` | Python |
| Prepare an independent run | `python infer.py --only aligned --prepare ../aligned-run` | Free directory name and disk for the copied inputs |
| Build a TeX-only project | `python scripts/package.py ../manuscript.zip` | Python, new file path |
| Package the complete paper, code and observations | `python scripts/package.py --research ../research.zip` | Python, both archive PDFs, verified inventory, new file path |
| Package just the first-digit programs | `python scripts/package_reader.py ../digits.zip` | Python, new file path |
| Package the partial free decoder | `python scripts/package_reader.py --whole ../decoder.zip` | Python, new file path |

`reproduce.py` is the entry point for verifying the released results. A clean comparison checks digests before analyzing the observations. To check every digest independently on Linux, run `sha256sum -c reproducibility/observations.sha256` from the project root. Summaries and precomputed LaTeX rows do not seed the clean comparison.

The earliest 20-recipient study and its feature controls are provided as observations with their protocols in [data](../data). The inference launcher starts with the subsequent extension. It does not recreate the original chat responses in `data/observations.json.gz` or `data/ablation.json.gz`. The CPU entry point reparses and checks them. The earlier experiments have their own output conventions. Consult [the original design](../experiment.tex) before combining any counts.

## Independent check of the final block

Run `"$PY4" decoder/verify_last.py` with the Transformers 4 environment below, the local Qwen2.5-0.5B snapshot and the supplied sweep data. The [standard Transformers replay](../decoder/verify_last.py) uses the entire input sequence with eager attention. It checks the two ordinary tokens on 608 equations per layout and 1,401 combinations of equation and scalar on each of five paths per layout. The [recorded run](lastcheck.txt) gave the same 14,010 winners as the separate forward calculation. It reports differences in the gap between the two highest logits. Arms 0 through 4 correspond to both outputs fixed, attention only, MLP only, attention reaching only the MLP and both responding.

## GPU setup

The GPU runs used one NVIDIA RTX A6000 with 48 GB of VRAM under Linux. The independent NumPy replay in the decoder group runs on the CPU. Large checkpoints use the CPU and stage layers on the GPU. The full suite can require many hours and substantial host RAM, disk and host-to-device bandwidth. In particular the Qwen4 files include large per-layer embedding tables. Check their individual sizes in [the verified manifest](../recent/q4_manifest.json). A small checkpoint or the saved numerical observations suffice to investigate many of the questions.

Use separate environments for the two Transformers generations. Versions in the requirements files match the recorded setup. The commands below assume Python 3.13, a compatible CUDA driver and a package source providing the CUDA 13 PyTorch build. The GPU launcher uses local weights and starts each experiment in a separate process.

```sh
python3.13 -m venv ../mult-v4
python3.13 -m venv ../mult-v5
export PY4="$PWD/../mult-v4/bin/python"
export PY5="$PWD/../mult-v5/bin/python"
"$PY4" -m pip install -r reproducibility/transformers4.txt
"$PY5" -m pip install -r reproducibility/transformers5.txt
"$PY4" -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
"$PY5" -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())'
```

Before running a selected group, obtain the corresponding full snapshots at the recorded revisions, subject to the providers' access conditions. This archive does not distribute the language models. The loader defaults to the Hugging Face Hub cache under `~/.cache/huggingface/hub/models--ORG--NAME/snapshots/REVISION`. Keep the repository subdirectories, including `tokenizer-compat` for Qwen4. The sources below give the exact revision identifiers.

| Group or source | Checkpoints | Revision source |
| --- | --- | --- |
| geometry | Output matrices from the original eleven plus Qwen2.5-1.5B and Qwen3.5-2B. Full interventions on the latter two. | [geometry/design.py](../geometry/design.py) and [forecasts](../geometry/PREDICTIONS.md) |
| `q25`, `q35s`, `q35m`, `q35b` | Qwen2.5-0.5B, Qwen3.5-0.8B, 4B and 9B-Base | [recent/checkpoints.py](../recent/checkpoints.py) |
| `g4`, `q4` | [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it), [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [recent/checkpoints.py](../recent/checkpoints.py) |
| `whole` | SmolLM2-1.7B, SmolLM3-3B, OLMo 2 1B, Granite 4.1-3B-Base and Granite 4.2-3B | [whole/scheme.py](../whole/scheme.py) |
| `extension` | Three base checkpoints and two chat checkpoints | [extension/models.py](../extension/models.py), [data/protocol.json](../data/protocol.json) |

In the **old chat protocol only**, `qwen4` and `gemma4` are size labels for 4B models of earlier generations. The new series uses the distinct keys `q4` and `g4`. The [recent runtime](../recent/runtime.py) and [whole-token runtime](../whole/run.py) also accept absolute paths through `MODEL_Q4`, `MODEL_Q35B`, `MODEL_G4`, `MODEL_SM3`, `MODEL_G41`, `MODEL_G42` and analogous upper-case checkpoint keys. Use the exact revisions in the tables. Legacy loaders expect the ordinary Hub cache.

### Verify attention configuration

For the four dense Qwen loaders, the archived `attention` field comes from the configuration passed to Transformers. It is null. The loader receives an explicit request for `sdpa` and applies it to a copy. The [separate check](../recent/verify_dense.py) instantiates each checkpoint on the CPU through that same loading path and checks every full attention module. Use the Transformers 5 environment and local weights. This checks the configuration, not the kernel chosen for a particular tensor shape.

```sh
"$PY5" recent/verify_dense.py q25 q35s q35m q35b
```

### Check the short sequences in Qwen3.5-9B-Base

The principal sweeps, the original free answers, opposed donors, paired substitutions and main joint edit use the Transformers 5.27.1 reference. In the 9B opposed-donor job, [the validation](../recent/short_sequence.py) first repeats three batches from the main free comparison, checks every recurrent output and asserts the generated token IDs against the archive. The analysis also checks these IDs and the tensor shapes.

The other 9B scripts in [recent](../recent/) and [generalization](../generalization/) calling `followup_model` use the single-chunk formula described in [Implementation](../implementation.tex). Search the inference scripts for that name to identify each use. Earlier and smaller checkpoints still use their ordinary runtime. Each invocation checks new shapes and samples calls against the library implementation. A discrepancy stops the run. For a separate reference run set `export Q35B_REFERENCE=1` before starting inference. The command list and resume signature include the choice for all jobs passing `q35b` as an argument. The independent validation still compares both methods. Keep this choice fixed across resumes.

## Locating the new tests

| Question | Analysis group | Inference and checks |
| --- | --- | --- |
| How early does the multiplier matter? | `circuit` | [Conflict](../circuit/CONFLICT.md) and [the two earlier heads](../circuit/BEFORE.md) |
| Can H7 and H8 convey the same change? | `decoder` | [Output projections](../decoder/COMMON.md), with a [second implementation before the output matrix](../decoder/common_check.py) |
| Does the read need a particular map? | `decoder` | [Redirecting a right-value change](../decoder/REDIRECT.md), [projecting M20](../decoder/DIGIT_SPACE.md) and [varying the cache](../decoder/AFTER_M20.md) |
| Can a single MLP activation carry the effect to the tens digit? | `decoder` | [Tracing a change to M22](../decoder/TRACE.md), [exchanges in both directions](../decoder/ORDER.md) |
| Does the last MLP make additional digits reachable? | `decoder` | [All 608 values of channel 3533](../decoder/ENVELOPE.md), [block 23 responses](../decoder/lastpaths.py), [digit inequalities](../decoder/envelope_report.py) |
| Can separate inputs suffice? | `decoder` | [Local search](../decoder/CUTSET.md), [subsets](../decoder/EIGHT.md), [real backgrounds](../decoder/NEUTRAL.md) |
| Are partial products interchangeable? | `decoder`, `recent`, `generalization` | [Additive routes](../decoder/AGREEMENT.md), [learned channels](../recent/LEARNED_CHANNELS.md), [crossed controls](../generalization/BASELINE.md) |
| Does a withheld high product predict the activation? | `decoder` | [Exclusions and fits](../decoder/FACTORIZATIONS.md), [other pairs](../decoder/WITNESSES.md), [within-answer contrasts](../decoder/BALANCE.md) |
| Are there other readings of the inputs? | `whole`, `generalization` | [Granite with matched lengths](../whole/SAME_WIDTH.md), [Qwen4 on longer equations](../generalization/TWO_READS.md) |
| Can one write interfere with the next digit? | `expert` | [Reset](../expert/RESET.md), [all subsets of later reads](../expert/HISTORY.md) and [paths in blocks 37 and 38](../expert/SIGNALS.md) |

These are the group names for `reproduce.py --only`. Use `python infer.py` to inspect inference ordering, batch sizes and model requirements. For a clean numerical check, leave `--write` off. The audits and CPU checks start from observations. Only the inference commands regenerate those observations from weights.

## Run and resume

```sh
python infer.py --help
python infer.py --only aligned
python infer.py --only aligned --run ../replay
```

The first two commands require no GPU. The third uses `PY4` and the Qwen2.5-0.5B checkpoint. The output directory must be new and outside the archive. A prepared or interrupted run continues with `python infer.py --resume ../replay`. The launcher checks the hash of programs and invocations, saves the next job index on completion, prints progress and writes individual logs to the run directory. Some jobs additionally cache completed groups. Keep the code, model revisions and numerical environment fixed when resuming. Starting a new run is appropriate when any of these change.

Without `--only` the GPU launcher requests all implemented jobs. Selected runs retain the recorded inputs of other groups and exclude the selected groups' old outputs. For instance `--only q4 expert` recomputes Qwen4 site discovery and the subsequent expert analyses. With `--only expert` the discovery outputs are supplied. The expert group also includes the Qwen2.5 comparisons that aim to set two digits separately. Both checkpoints are needed for this group. Use the printed commands to check which interpreters and checkpoints are needed. A study may depend on inputs produced by others. The generalization group regenerates the site selections from the eleven development scans before using them. The same dependency is handled when running only that group on a CPU.

After inference, run the analysis in the **new** directory with the CPU environment.

```sh
cd ../replay
python reproduce.py --write --new-observations
```

This recomputes exhibits for the new observations. It cannot certify that new measurements match the released ones. The archived results use recorded batch layouts, full-vocabulary greedy decoding where stated, and model-specific attention and expert backends. Different kernels, precision or padding can change even a clean prediction. The [implementation notes](../implementation.tex) and corresponding sections of the supplement describe checks of these sensitivities. The [Qwen4 weight check](../recent/verify_weights.py) verifies shard sizes and hashes. Text-only loading, the grouped expert calculation and comparison to the vendor implementation have independent checks in [recent](../recent/).

## What is being counted?

A direction is an ordered recipient and source. Both orientations may occur. A pair can require two different predictions to satisfy one specific hypothesis. The same equation can occur in many directions or requests. Clean eligibility is defined for each experiment and can change with batch layout. The manuscript distinguishes freely generated answers ending in a newline, first-token choices, teacher-forced scores and restricted calculations among ten digits. A score for one of those tasks does not measure the others.

The experiment notes describe which results motivated follow-ups. Selection on earlier observations, reuse of left operands, outcome-filtered subsets and the small range of arithmetic inputs all limit generalization. Coverage is strongest for multiplication with two digits on the left and one on the right.
