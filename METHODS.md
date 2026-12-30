# How Quilltrim was built and scored

[Overview](README.md) · [Native format](COMPATIBILITY.md) · [Sources](NOTICES.md)

## What changed

The base is the instruction model Inkling-2-Mini. The adapter updates attention, the routed experts and the output head. It leaves the native three-pass loop schedule intact. The name r31s50 identifies a blend. It does not mean 50 optimizer steps.

| Component | How it contributed |
|---|---|
| r5s45 | Math rollouts with correctness, repetition and conditional length feedback, trained with a sequence policy objective (GSPO). At update 45 the reconstructed schedule contains 1,440 visits to a pool of 822 retained trajectories from 135 groups. |
| r19s10 | Supervised training from stock on conversation, knowledge, coding, instruction following and longer math. Update 10 represents 160 visits from a 1,489-record pool. |
| blend60 | Pairwise interpolation of corresponding FP32 LoRA factors from r5s45 toward r19s10. |
| r30s2 | Supervised continuation from blend60 on accepted instruction-following responses. Four draws on each of 100 prompts yielded 41 passing draws. Filtering left 33 records from nine prompts. The selected two batches used 32 slots across those nine prompts. |
| r31s50 | Interpolation halfway from blend60 toward r30s2. |

The exposure counts come from reproducing recorded batch order and checking step lengths. Duplicates count as visits. These counts do not measure independent supervision. The sources span self-generated responses, third-party conversations and teacher demonstrations.

### Why the order matters

For every corresponding A and B tensor, the original operation was

```python
blend60 = torch.lerp(r5s45, r19s10, 0.60)
r31s50 = torch.lerp(blend60, r30s2, 0.50)
```

The reconstruction matched every FP32 value across 434 tensors at both stages. For a factor update proportional to BA, interpolating the factors at fraction t produces the following product before any scaling.

```text
(1-t)^2 B0 A0 + t(1-t) (B0 A1 + B1 A0) + t^2 B1 A1
```

The middle terms combine factors from different parents. A blend of already multiplied updates would omit them. The final results cannot isolate GSPO, supervised training, response filtering or interpolation.

## Scoring protocol

These are the campaign’s matched strict standard prompts, temperature 0.7, high reasoning effort (0.9), top-p 1, top-k disabled and high 64K budget. GPQA Diamond used a 64,000 generation cap and the others used 65,536. Those are historical request settings. A new installation must fit the input and output into its available context.

MATH dev was sampled from the MATH training split for development, with 64 level-4 and 64 level-5 problems. The BFCL seed formula depends on how many items had completed when a request started. IFEval used the Cookbook checker, whose handling of unsupported constraints can differ from the upstream evaluator. These campaign grades should not be compared directly with official leaderboard scores.

The audit paired the same item identifiers in both arms and recomputed every aggregate from stored grading flags and completion lengths. It did not rerun the graders. Saved configurations corroborate temperature, effort and model labels for MMLU-Pro, IFEval, GSM8K, SuperGPQA and MATH dev. For the other four we rely on the campaign record, evaluation code and operator confirmation. There is no complete independent record of identical per-request seeds or server builds. One scored draw per item does not imply deterministic replay.

| Benchmark | Campaign scoring rule and scope |
|---|---|
| GPQA Diamond, MMLU-Pro, SuperGPQA | Extract the final multiple-choice label and compare it with the key. The last two are 200-item samples. |
| AIME 2026, HMMT Nov 2025 | Score the extracted contest answer, using boxed-answer and numeric handling. Each contest has 30 items. |
| IFEval | Campaign checker required every checked constraint on the prompt to pass. A length stop could still earn credit. |
| GSM8K | Extract the numerical answer on 200 items. |
| MATH dev | Normalize and compare the final math answer on 128 development items. |
| BFCL standard | Single-function v3 simple items under the standard prompt. The campaign matcher normalized names and keys and checked allowed argument values. Extra arguments could pass. This is a campaign score. |

### Paired results

| Benchmark | Correct, stock / r31s50 | Wins / losses / ties | Length stops, stock / r31s50 | Generated tokens, stock / r31s50 | Paired p |
|:---|---:|---:|---:|---:|---:|
| GPQA Diamond | 167 / 169 | 8 / 6 / 184 | 11 / 3 | 2,839,605 / 1,495,596 | 0.7905 |
| AIME 2026 | 28 / 29 | 1 / 0 / 29 | 2 / 1 | 449,936 / 272,329 | 1.0000 |
| HMMT Nov 2025 | 24 / 26 | 3 / 1 / 26 | 5 / 1 | 622,506 / 393,348 | 0.6250 |
| MMLU-Pro | 165 / 167 | 8 / 6 / 186 | 5 / 0 | 1,030,217 / 362,663 | 0.7905 |
| IFEval | 184 / 183 | 6 / 7 / 187 | 2 / 2 | 474,596 / 370,496 | 1.0000 |
| GSM8K | 192 / 192 | 2 / 2 / 196 | 0 / 0 | 119,701 / 98,958 | 1.0000 |
| SuperGPQA | 115 / 120 | 16 / 11 / 173 | 12 / 0 | 1,939,891 / 834,463 | 0.4421 |
| MATH dev | 124 / 127 | 3 / 0 / 125 | 2 / 0 | 361,783 / 185,075 | 0.2500 |
| BFCL standard | 276 / 284 | 20 / 12 / 368 | 0 / 0 | 132,763 / 92,019 | 0.2153 |

A win is an item r31s50 alone got right. A loss is an item only stock got right. Ties include shared errors. The exact two-sided sign test doubles the smaller binomial tail among discordant pairs, capped at one. Each reported p-value is unadjusted and exploratory. The calculation assumes independent items and equiprobable directions under the null. Related prompts and post hoc selection limit interpretation.

### Length stops and weighting

A length stop records exhaustion of the generation budget. The table preserves the campaign’s grade. One stock and two r31s50 IFEval responses received credit at the limit. Counting those as failures gives 183/200 versus 181/200 on IFEval. The other rows are unaffected. The paired directions under that alternative cannot be recovered from marginal counts alone.

Across 1,586 positions stock scored 1,275 (80.39%) and r31s50 scored 1,297 (81.78%). Equal weight per benchmark gives 83.51% and 85.55%. r31s50 won 67 and lost 45 with 1,474 ties.

Generated tokens fell from 7,970,998 to 4,104,947, a reduction of 3,866,051 (48.50%). Stock had 39 length stops and r31s50 had 7.

Of the 22 extra correct answers on net, 16 came from the 41 pairs where at least one model hit the limit. On the 1,545 pairs where both finished, r31s50 won 50 and lost 44, a net gain of 6.

The two length groups are defined by observed behavior. A model can change which items land in each group. The split describes the recorded outcomes and cannot establish what either model would have done with a different cap.

Item weighting gives a 400-item test more influence than a 30-item test. Equal weighting averages the nine individual percentages before rounding. Neither weighting estimates performance on a random user workload. Generated tokens exclude prompt tokens. Earlier completion can affect accuracy under a cap. These data do not show whether the adapter improved reasoning independently of completion.

### Data dictionary

In [results.csv](results.csv), `n` counts matched items. `stock` and `r31s50` are correct counts. `wins` and `losses` use the candidate perspective. `*_length` counts length stops, `*_credit_at_length` counts successes among those stops, `both_stop` counts pairs where neither hit the limit, `both_stop_wins` and `both_stop_losses` count discordant outcomes among those pairs, `*_generated` counts generated tokens and `cap` is the per-draw generation ceiling. The shorter column prefix `r31` refers to r31s50 throughout.

### Limits of the evidence

The reported set was chosen after the outcomes were available. It includes development data and repeated checkpoint selection. A limited normalized prompt check found no exact hits in the compared training pools for the five evaluations with comparable text. Four could only be paired by identifier for this check. Similar problems, teacher exposure, pretraining and earlier development use remain possible. No sealed confirmation or general improvement claim follows. The aggregate files cannot establish source independence, reproduce individual grades or reconstruct the parent weights.
