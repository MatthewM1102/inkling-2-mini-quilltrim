"""Opt-in native Tinker upload, restore and sampling helpers for Quilltrim."""
from pathlib import Path
import hashlib

if __package__:
    from .validate_adapter import CONFIG, MODEL, DIGEST, verify, check_config
else:
    if __name__ == "__main__":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from validate_adapter import CONFIG, MODEL, DIGEST, verify, check_config

FILE = "adapter_model.safetensors"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
FILES = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}


def download_tokenizer(directory):
    """Fetch the four pinned public files into a new directory, without Hub cache metadata."""
    from huggingface_hub import hf_hub_download
    from shutil import copyfile
    target = Path(directory)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new tokenizer directory")
    files = {}
    for name, expected in FILES.items():
        src = Path(hf_hub_download(
            repo_id="thinkingmachines/Inkling-2-Mini", filename=name,
            revision=REVISION, token=False,
        ))
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError("Tokenizer revision mismatch")
        files[name] = src
    target.mkdir()
    for name, src in files.items():
        copyfile(src, target / name)
    return target


def make_request(directory, text, seed, *, temperature=0.7, cap=512):
    """Offline only. Never load model weights or remote code."""
    folder = Path(directory)
    if folder.is_symlink() or {f.name for f in folder.iterdir()} != set(FILES):
        raise ValueError("Use a clean tokenizer directory with the four pinned files")
    for name, expected in FILES.items():
        p = folder / name
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError("Tokenizer revision mismatch")
    if not isinstance(text, str) or not text.strip() or "<|" in text:
        raise ValueError("Supply ordinary nonempty text")
    from transformers import AutoTokenizer
    from tinker import types
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                              trust_remote_code=False)
    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                        add_generation_prompt=True, tokenize=True,
                                        return_dict=True, reasoning_effort=0.9)["input_ids"]
    if type(cap) is not int or cap <= 0 or len(ids) + cap > 65536:
        raise ValueError("Input and response allowance must fit the context")
    if type(seed) is not int or seed < 0 or temperature not in (0.0, 0.7):
        raise ValueError("Unsupported settings")
    params = types.SamplingParams(max_tokens=cap, temperature=temperature, top_p=1.0,
                                   top_k=-1, seed=seed, stop=[200006])
    return dict(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)


def open_candidate(path, project, rest, service, *, authorize=None):
    """Native Tinker upload and restore. No client creation, embedded access or default approval.

    The caller checks project access, pricing, storage capacity and receipts. Do not retry an uncertain operation.
    """
    if not callable(authorize) or not isinstance(project, str) or not project.strip():
        raise PermissionError("An authorized private installation is required")
    from tinker import types
    info = verify(path)
    check_config(CONFIG)
    lora = types.LoraConfig(**CONFIG)

    def allow(stage, evidence):
        if authorize(stage, MODEL, project, DIGEST, evidence) is not True:
            raise PermissionError("Stage refused")

    allow("start", info)
    start = rest.external_weights_upload_start(
        base_model=MODEL, lora_config=lora, destination_project_id=project).result()
    if set(start.urls) != {FILE}:
        raise ValueError("Unexpected upload request")
    allow("transfer", start)
    start.urls[FILE].upload(Path(path))
    allow("finish", start)
    external = rest.external_weights_upload_finish(start.upload_id).result()
    allow("restore", external)
    trainer = service.create_training_client_from_state(
        path=external.tinker_path, base_model=MODEL).result()
    allow("snapshot", trainer)
    sampler = trainer.save_weights_and_get_sampling_client().result()
    allow("verify", sampler)
    return sampler
