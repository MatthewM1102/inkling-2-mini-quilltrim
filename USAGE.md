# Using Quilltrim with Inkling 2 Mini

[Download the adapter](https://huggingface.co/MatthewM1102/Quilltrim-Inkling-2-Mini/resolve/main/adapter_model.safetensors?download=true) · [Model card](https://huggingface.co/MatthewM1102/Quilltrim-Inkling-2-Mini) · [Code and tests](https://github.com/MatthewM1102/inkling-2-mini-quilltrim) · [Apache 2.0](LICENSE)

Quilltrim is the complete **r31s50 rank-32 LoRA adapter** in Tinker's native external-weights format. It needs the instruction version of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). The download contains the learned factors only. No base model, training state or private service identifier is required in the download.

## Download and verify

Save the download above as `weights/adapter_model.safetensors`. Alternatively, with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed, run the following from a new directory.

```console
hf download MatthewM1102/Quilltrim-Inkling-2-Mini adapter_model.safetensors --local-dir weights
```

Verify the **1,484,518,688-byte** file before importing it. The following command works on Windows, macOS and Linux with Python 3.11 or later. Adjust the path if you used the browser.

```console
python -c "import hashlib, pathlib, sys; p=pathlib.Path('weights/adapter_model.safetensors'); h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(); print(h); sys.exit(0 if h=='4c6685281d96a9bb7df1938756d73f0a9e00ceebd183680135f24f16564beac2' else 'Wrong file or incomplete download')"
```

For a full check of all 434 tensors, download the [GitHub repository](https://github.com/MatthewM1102/inkling-2-mini-quilltrim/archive/refs/heads/main.zip) and extract it. Keep the extracted repository next to the `weights` directory. From the repository root, run the following with the path to your download. The validator uses the Python standard library and makes no network calls.

```console
python validate_adapter.py ../weights/adapter_model.safetensors
```

A successful check reports 217 factor pairs and 371,116,032 finite FP32 values. If validation fails, stop and check the file and digest. A small Git LFS pointer is insufficient.

## Restore in Tinker

The [external-weights interface](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/) needs a Tinker account, access to the specified model and a project that can store the imported checkpoint. Check [pricing and access](https://thinkingmachines.ai/tinker/pricing/) and [storage limits](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/) first. Uploading, restoring and sampling use hosted services.

Use Python 3.12 in a clean virtual environment. Run the commands from the extracted GitHub directory. Set `TINKER_API_KEY` in your environment using your own credentials. Set `TINKER_PROJECT_ID` to your own project ID for the example below. Keep credentials, upload URLs and checkpoint handles private.

```console
python -m pip install -r requirements-native.txt
python -c "from native_example import download_tokenizer; download_tokenizer('inkling-tokenizer')"
```

The helper downloads four [pinned tokenizer files](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) for prompt rendering, checks their hashes and copies only those files into a new directory. Use a fresh directory name if `inkling-tokenizer` already exists and adjust the request below. Tinker provides the base model. The instructions use `thinkingmachines/Inkling-2-Mini:peft:65536:free` with rank 32 and `train_attn`, `train_mlp` and `train_unembed` enabled. Preserve all three groups. Do not substitute the Base variant or an attention-only configuration.

### Run a first request

Run the following Python example interactively from the GitHub directory after reviewing the hosted operations. Adjust the weights path if necessary. The example uses the included [native helper](https://github.com/MatthewM1102/inkling-2-mini-quilltrim/blob/main/native_example.py). It validates the local file, requests a single-file upload, restores weights without optimizer state and creates a sampling client. Review each prompt for the intended model and project. Check your project before retrying any interrupted transfer.

```python
import os
from pathlib import Path
import tinker
from native_example import make_request, open_candidate

weights = Path("../weights/adapter_model.safetensors")
project = os.environ["TINKER_PROJECT_ID"]
request = make_request(
    "inkling-tokenizer", "What is 14 times 12? Give just the result.",
    seed=318700, temperature=0.0, cap=512,
)

def approve(stage, model, destination, digest, evidence):
    if destination != project or model != "thinkingmachines/Inkling-2-Mini:peft:65536:free":
        return False
    return input(f"{stage} for {model} in {destination}? [y/N] ").strip().lower() == "y"

rest = tinker.RestClient()
service = tinker.ServiceClient(project_id=project)
sampler = open_candidate(weights, project, rest, service, authorize=approve)
if input("Send one sample request? [y/N] ").strip().lower() == "y":
    response = sampler.sample(**request).result()
    sequence = response.sequences[0]
    print("Generated tokens", len(sequence.tokens), "Stop reason", sequence.stop_reason)
```

The last line checks that the service returned a sequence. A token count alone cannot verify the answer or establish parity with an earlier run. Keep the same sampling client for additional prompts. No optimizer step is needed.

## Compatibility

A previous private import of these exact bytes produced working Tinker samples. The file layout, tokenizer inputs and SDK call sequence have been checked offline. A new end-to-end import from this public release has not been verified. See [compatibility details](https://github.com/MatthewM1102/inkling-2-mini-quilltrim/blob/main/COMPATIBILITY.md) for the tensor layout and checks.

This release does not include a standalone model, a Transformers PEFT conversion or a GGUF file. Renaming the tensor file or guessing a LoRA scaling factor cannot establish compatibility with another runtime.
