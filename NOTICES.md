# Notices and sources

## Scope of this draft

The proposed [MIT + No Capture 1.1](LICENSE) covers the author’s original documentation and any original software in this directory only. The identifier is `LicenseRef-MITNC-1.1`. This source-available license excludes specified parties and uses, requires retention of its notice and includes downstream conditions. See the [upstream license text](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE). Only the copyright line has been customized. Publication and the grant remain subject to approval.

The license does not grant exclusive rights in factual measurements. No third-party dataset, evaluation question, model, adapter, software package, original log or service access is distributed. External works retain their respective terms. A reference identifies provenance and implies no affiliation or endorsement.

## Graphics

The Quilltrim banner was generated with an AI image tool. The original file retains its embedded Content Credentials. The two charts use the nine aggregate results reported here. The proposed documentation license covers original chart design to the extent the author holds those rights. No exclusive claim is made to the generated artwork, measurements or third-party marks.

## Model and software

- Thinking Machines Lab, [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c), [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The separate experimental adapter changes low-rank factors through training and interpolation. No model file is included.
- Thinking Machines Lab, [Tinker](https://github.com/thinking-machines-lab/tinker) and [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook). Hosting is subject to [service terms](https://thinkingmachines.ai/legal/terms/). The original campaign used an Inkling renderer from [Prime Intellect](https://github.com/PrimeIntellect-ai) and Tinker evaluation utilities. Optional local tokenization uses [Transformers](https://github.com/huggingface/transformers).

## Training sources

The historical experiments selected, rendered and sampled records from the sources below. Accepted generated responses were used in parts of the training mix. The experiments also included teacher-authored and synthetic lessons. This notice does not authorize redistribution of material drawn from them.

- Dan Hendrycks and collaborators, [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) and [MMLU auxiliary training](https://huggingface.co/datasets/cais/mmlu). See the original [MATH](https://github.com/hendrycks/math/blob/main/LICENSE) and [MMLU](https://github.com/hendrycks/test/blob/master/LICENSE) notices.
- Agentica team, [DeepScaleR Preview](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset), including problems with separate upstream sources.
- [Code Alpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k), Sahil Chaudhary. See the [original data license](https://github.com/sahil280114/codealpaca/blob/master/DATA_LICENSE) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The mirror’s label differs.
- Ai2, [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) and [IF multi-constraint prompts](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5). The databases are available under [Open Data Commons Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). Individual messages and third-party outputs can have additional conditions.

## Evaluation sources

Only computed aggregate outcomes are reported. No questions, answer keys, model responses or modified copies of test sets are included.

- Rein et al., [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa). Access to the original source is gated.
- MathArena, [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) and [HMMT November 2025](https://huggingface.co/datasets/MathArena/hmmt_nov_2025), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Underlying contests are credited to the Mathematical Association of America and the Harvard-MIT Mathematics Tournament respectively. The campaign rendered the questions for evaluation and summarized scores.
- TIGER Lab, [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). Google Research, [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval). OpenAI, [GSM8K](https://huggingface.co/datasets/openai/gsm8k).
- M-A-P team, [SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA). The database is available under [Open Data Commons Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). Underlying content retains its original terms.
- MATH dev uses a development sample of the MATH training split credited above. The Gorilla project’s [Berkeley Function Calling Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) supplied the simple function tasks.
