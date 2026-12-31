![Quilltrim wordmark and a teal feather on a navy background](./quilltrim.png)

# Quilltrim · Inkling 2 Mini

An independent community project exploring how a rank-32 adapter changes the answers and generation length of [Thinking Machines’ Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Quilltrim is the release name for checkpoint r31s50.

[**Download the complete adapter**](https://huggingface.co/MatthewM1102/Quilltrim-Inkling-2-Mini/resolve/main/adapter_model.safetensors?download=true) · [Setup and first request](USAGE.md) · [Model card](https://huggingface.co/MatthewM1102/Quilltrim-Inkling-2-Mini) · [Apache 2.0](LICENSE)

The 1.48 GB download contains all 434 LoRA tensors in Tinker's native external-weights format. This repository contains the instructions, a file validator, the aggregate results and an offline calculator. The base model is available separately.

![Across 1,586 questions, generated tokens fell 48.5% from 7,970,998 to 4,104,947. Correct answers rose from 1,275 to 1,297.](./token-comparison.png)

## Benchmarks used

Both models received the **same strict standard prompt within each benchmark, at temperature 0.7 and a high budget of 64K**. The campaign recorded one scored response per model per item. The generation cap was 64,000 tokens for GPQA Diamond and 65,536 for the other eight. Deltas use unrounded counts.

| Benchmark | N | Stock (%) | r31s50 (%) | Change (pp) |
|:---|---:|---:|---:|---:|
| GPQA Diamond | 198 | 84.34 | 85.35 | +1.01 |
| AIME 2026 | 30 | 93.33 | 96.67 | +3.33 |
| HMMT Nov 2025 | 30 | 80.00 | 86.67 | +6.67 |
| MMLU-Pro | 200 | 82.50 | 83.50 | +1.00 |
| IFEval | 200 | 92.00 | 91.50 | -0.50 |
| GSM8K | 200 | 96.00 | 96.00 | 0.00 |
| SuperGPQA | 200 | 57.50 | 60.00 | +2.50 |
| MATH dev | 128 | 96.88 | 99.22 | +2.34 |
| BFCL standard | 400 | 69.00 | 71.00 | +2.00 |

Across 1,586 positions stock scored 1,275 (80.39%) and r31s50 scored 1,297 (81.78%). Equal weight per benchmark gives 83.51% and 85.55%. r31s50 won 67 and lost 45 with 1,474 ties.

Generated tokens fell from 7,970,998 to 4,104,947, a reduction of 3,866,051 (48.50%). Stock had 39 length stops and r31s50 had 7.

Of the 22 extra correct answers on net, 16 came from the 41 pairs where at least one model hit the limit. On the 1,545 pairs where both finished, r31s50 won 50 and lost 44, a net gain of 6.

![Accuracy versus stock on nine benchmarks. Seven scores rose, GSM8K tied, and IFEval dropped 0.50 percentage points. The table above lists every change.](./benchmark-changes.png)

The adapter improved seven scores and tied GSM8K. It lost one correct answer on IFEval. On AIME 2026, one question accounts for the entire increase. The nine reported benchmarks were selected after evaluation. They include development data and subsets. Individual paired tests do not establish a reliable improvement. Token counts alone cannot establish speed or cost savings.

## Reproduce the numbers

Use a clean copy of this directory with CPython 3.12.15. These commands run offline with the standard library.

```console
python reproduce.py
python test_release.py
```

The first command reads [nine aggregate rows](results.csv) and reconstructs both tables, paired results and token counts. The second checks the arithmetic, file validator and simulated SDK flow. [Methods](METHODS.md) explains grading, uncertainty and training. There are no prompts, completions or per-item records here, so the commands cannot independently regrade answers or retrain the model.

## Verify the downloaded adapter

```console
python validate_adapter.py "/path/to/adapter_model.safetensors"
```

The check reads the entire file. It requires the expected byte length, all 434 FP32 tensors, complete coverage, finite weights and the exact SHA-256 below.

```text
4c6685281d96a9bb7df1938756d73f0a9e00ceebd183680135f24f16564beac2
```

Success confirms file identity. [Compatibility and installation](COMPATIBILITY.md) distinguishes the historical private Tinker import, the offline checks and the unverified fresh installation. The optional SDK example does nothing when executed as a script. No other runtime is advertised.

## Licensing

The Quilltrim adapter, instructions and original project code are available under the [Apache License, Version 2.0](LICENSE). Third-party materials retain their own terms. See [notices and sources](NOTICES.md) for attribution and [SHA256SUMS](SHA256SUMS) for file digests.
