"""Offline identity and layout verifier for Quilltrim r31s50. Never loads a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from array import array
from pathlib import Path

DIGEST = "4c6685281d96a9bb7df1938756d73f0a9e00ceebd183680135f24f16564beac2"
SIZE = 1_484_518_688
CONFIG = {"rank": 32, "train_attn": True, "train_mlp": True, "train_unembed": True}
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON member")
    return dict(items)


def check_config(value):
    require(type(value) is dict and set(value) == set(CONFIG), "unexpected native configuration")
    for k, v in CONFIG.items():
        require(type(value[k]) is type(v) and value[k] == v, "configuration mismatch")


def layout():
    shapes = {}

    def pair(stem, a, b):
        shapes[stem + ".lora_A.weight"] = a
        shapes[stem + ".lora_B.weight"] = b

    for layer in range(24):
        base = f"language_model.layers.{layer}."
        attn = {"gate_attn": (2304, 3072), "wk_dv": (2304, 1024),
                "wo_ud": (3072, 2304), "wq_du": (2304, 3072),
                "wr_du": (2304, 384), "wv_dv": (2304, 1024)}
        for name, (nin, nout) in attn.items():
            pair(base + "attn." + name, [32, nin], [nout, 32])
        for name in ("w1", "w3"):
            pair(base + "mlp.experts." + name, [1, 32, 2304], [128, 1152, 32])
        pair(base + "mlp.experts.w2", [128, 32, 1152], [1, 2304, 32])
    pair("language_model.lm_head", [32, 2304], [201024, 32])
    return shapes


def inspect_header(header, expected, size):
    require(type(header) is dict and header.get("__metadata__") == {"format": "pt"}, "metadata")
    require(set(header) == set(expected) | {"__metadata__"}, "missing or unexpected tensor family")
    regions = []
    for key, shape in expected.items():
        item = header[key]
        require(type(item) is dict and set(item) == {"dtype", "shape", "data_offsets"}, "descriptor")
        require(item["dtype"] == "F32" and item["shape"] == shape and
                all(type(x) is int for x in item["shape"]), "tensor type or shape")
        span = item["data_offsets"]
        require(type(span) is list and len(span) == 2 and all(type(x) is int for x in span), "offset")
        a, b = span
        require(b - a == 4 * math.prod(shape), "tensor length")
        regions.append((a, b))
    cursor = 0
    for a, b in sorted(regions):
        require(cursor == a and b > a, "overlap or hole")
        cursor = b
    require(cursor == size, "incomplete coverage")
    return cursor // 4


def finite(chunk):
    # Classify every IEEE 754 binary32 bit pattern, including signaling NaNs.
    words = array("I")
    require(words.itemsize == 4, "requires 32-bit unsigned int")
    words.frombytes(chunk)
    if sys.byteorder != "little":
        words.byteswap()
    return not any((x & 0x7f800000) == 0x7f800000 for x in words)


def inspect_stream(f, expected, size, checksum):
    prefix = f.read(8)
    require(len(prefix) == 8, "truncated file")
    n = struct.unpack("<Q", prefix)[0]
    require(2 <= n <= min(1 << 20, size - 8) and n % 8 == 0, "header length")
    raw = f.read(n)
    require(len(raw) == n and raw.startswith(b"{"), "invalid header")
    header = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    count = inspect_header(header, expected, size - 8 - n)
    h = hashlib.sha256(prefix + raw)
    remaining = 4 * count
    while remaining:
        chunk = f.read(min(remaining, 4 << 20))
        require(chunk and len(chunk) % 4 == 0, "short or misaligned payload")
        require(finite(chunk), "nonfinite weight")
        h.update(chunk)
        remaining -= len(chunk)
    require(not f.read(1), "trailing data")
    require(h.hexdigest() == checksum, "checksum mismatch")
    return count


def verify(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "expected regular file")
    require(path.stat().st_size == SIZE, "wrong byte length")
    expected = layout()
    with path.open("rb") as f:
        count = inspect_stream(f, expected, SIZE, DIGEST)
    require(count == 371_116_032 and len(expected) == 434, "unexpected totals")
    return {"sha256": DIGEST, "bytes": SIZE, "finite_fp32": count, "attention": 288,
            "expert": 144, "head": 2, "factor_pairs": 217, "tensors": len(expected),
            "base_tensors": 0, "runtime_tested": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.weights), sort_keys=True))
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        parser.exit(1, "Rejected: file, layout, payload or identity check failed.\n")


if __name__ == "__main__":
    main()
