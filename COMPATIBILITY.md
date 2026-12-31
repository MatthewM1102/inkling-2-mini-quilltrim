# Adapter format and installation status

[Overview](README.md) · [Methods](METHODS.md)

| Check | Status | What the evidence covers |
|---|---|---|
| File identity and structure | Verified | SHA-256, header, exact shape inventory, byte coverage and finite FP32 scan |
| Tinker external weights | Historical import verified | The original file was accepted in a private project and restored without optimizer state. Sampling records link the resulting sampler to 2,201 earlier responses in a separate study. |
| Tokenizer and request construction | Offline check passed | Eight synthetic single-turn prompts matched the historical renderer token for token. SDK request construction and five method signatures were checked. |
| Fresh upload and reference comparison | Untested | Requires a permitted account and a live test. The mocked sequence cannot verify authentication, serving scale or behavior. |
| Cookbook 0.5.9 adapter conversion | Precondition failed | The original custom configuration lacks the required `lora_alpha` and `r`. No converted artifact was produced. |

The historical import and the benchmark scorecard are separate evidence. There is no verified local inference or third-party serving route.

## Identify the file

Expect exactly `adapter_model.safetensors`, 1,484,518,688 bytes, SHA-256 `4c6685281d96a9bb7df1938756d73f0a9e00ceebd183680135f24f16564beac2`. The native configuration is rank 32 with attention, MLP and unembedding enabled. Its 217 pairs cover 24 layers and the output head. In the table, each pair represents a product B times A.

| Native projection | A shape | B shape | Pairs |
|---|---|---|---:|
| gate_attn, wq_du | 32 × 2304 | 3072 × 32 | 48 |
| wk_dv, wv_dv | 32 × 2304 | 1024 × 32 | 48 |
| wo_ud | 32 × 3072 | 2304 × 32 | 24 |
| wr_du | 32 × 2304 | 384 × 32 | 24 |
| Expert w1, w3 | 1 × 32 × 2304 | 128 × 1152 × 32 | 48 |
| Expert w2 | 128 × 32 × 1152 | 1 × 2304 × 32 | 24 |
| lm_head | 32 × 2304 | 201024 × 32 | 1 |

An expert dimension of one shares that side across 128 experts. Parent exports use alpha 32 and rank 32 with ordinary LoRA scaling, giving an export multiplier of one. The supplied native file does not declare an alpha. A fresh service’s effective scaling has yet to be verified. Do not assign an alpha to obtain a conversion. Fused expert layouts and a padded output head also require a validated mapping.

## Native Tinker workflow

[Download Quilltrim and run the first request](USAGE.md) for a step-by-step example. This section describes the checks and SDK interfaces in more detail. A fresh end-to-end installation from the public download remains unverified. The [optional example](native_example.py) requires caller-supplied clients and an authorization function. It has no command-line entry point.

1. Use CPython 3.12.15. Check the exact file with `python validate_adapter.py "/path/to/adapter_model.safetensors"`. Keep that original read-only. Do not supply a configuration from another checkpoint.
2. In a separate approved environment, install the [optional direct dependencies](requirements-native.txt) with `python -m pip install -r requirements-native.txt`. Obtain only `config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the [pinned upstream revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). Place exactly those four files in a clean directory. The example verifies each hash.
3. Check access to a private project, the exact model `thinkingmachines/Inkling-2-Mini:peft:65536:free`, all zero rates and storage headroom. [Free-tier conditions](https://thinkingmachines.ai/tinker/pricing/) include rate limits and a positive balance for prepaid accounts. [Organization storage](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) has both a 100 GB and a 100-checkpoint limit. Allow for the upload, trainer snapshots and sampler. Stop on uncertainty. The example does not check prices or reserve capacity itself.
4. After explicit approval, an operator supplies authenticated Tinker RestClient and ServiceClient instances scoped to the same project. The function below uses the single-file external upload API, restores weights only and obtains a snapshot sampler. Use the callback to review the target, file digest and service evidence at each stage. Confirm project privacy, pricing and capacity separately. Inspect the provider’s readbacks independently. Do not record access links or retry ambiguous requests.

```python
from native_example import make_request, open_candidate

def authorized_trial(file_path, tokenizer_dir, text, seed, project, rest, service, authorize):
    request = make_request(tokenizer_dir, text, seed, temperature=0.0, cap=512)
    sampler = open_candidate(file_path, project, rest, service, authorize=authorize)
    # Separate authorization is required before inference.
    return sampler, request
```

5. After verifying the sampler and separately clearing the sampling request, the SDK call is `sampler.sample(**request).result()`. Never forward hidden reasoning, credentials or unfiltered raw sequences. Compare final answers and provider-supported probability diagnostics privately against the known reference and stock. Halt on unexplained drift or silent stock fallback.

The pinned tokenizer renders the native user turn with effort 0.9 and generation enabled. Leave the model’s three passes unchanged. Stop token 200006 ends sampling. The example uses one response, top-p 1, top-k disabled and a supplied seed. The short deterministic installation test differs from the historical stochastic benchmark. The combined input and output allowance must fit 65,536 tokens.

See the official [checkpoint guide](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/), [adapter conversion guide](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/lora-adapter/) and [Hub publishing guide](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/publish-hub/). These describe platform features. Compatibility depends on the specific artifact.
