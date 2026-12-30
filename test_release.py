"""Use only in-memory fixtures and local public files."""
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_adapter as v
import native_example as native
import reproduce as r


def fixture(values=(1., -1.), start=4):
    h = {"__metadata__": {"format": "pt"},
         "a": {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]},
         "b": {"shape": [1], "dtype": "F32", "data_offsets": [start, start + 4]}}
    raw = json.dumps(h).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + struct.pack("<ff", *values)


def inspect(raw, original=None):
    return v.inspect_stream(io.BytesIO(raw), {"a": [1], "b": [1]}, len(raw),
                            hashlib.sha256(original or raw).hexdigest())


class Layout(unittest.TestCase):
    def test_reference(self):
        expected = v.layout()
        self.assertEqual(len(expected), 434)
        self.assertEqual(sum(map(math.prod, expected.values())), 371116032)
        self.assertEqual([sum(part in k for k in expected)
                          for part in (".attn.", ".experts.", ".lm_head.")], [288, 144, 2])
        self.assertEqual(inspect(fixture()), 2)
        v.check_config(dict(v.CONFIG))

    def test_corruption(self):
        raw = fixture()
        with self.assertRaisesRegex(ValueError, "checksum"):
            inspect(raw[:-1] + bytes([raw[-1] ^ 1]), raw)

    def test_family(self):
        h = {k: {} for k in v.layout() if ".experts." not in k}
        h["__metadata__"] = {"format": "pt"}
        with self.assertRaisesRegex(ValueError, "family"):
            v.inspect_header(h, v.layout(), 0)

    def test_config(self):
        for setting in ({"rank": 16}, {"train_unembed": False}, {"train_attn": 1},
                        {"train_mlp": False}, {"alpha": 32}):
            with self.assertRaises(ValueError):
                v.check_config(v.CONFIG | setting)

    def test_edges(self):
        for raw in (fixture(start=0), fixture()[:-1], fixture()+b"!",
                    fixture((1., math.nan)), fixture((math.inf, 3.)), b""):
            with self.assertRaises(ValueError):
                inspect(raw)
        with self.assertRaises(ValueError):
            v.unique([("t", 1), ("t", 1)])


class Arithmetic(unittest.TestCase):
    def test_results(self):
        rows = r.read(HERE / "results.csv")
        self.assertEqual([sum(d[k] for d in rows.values()) for k in
                          ("n", "stock", "r31s50", "wins", "losses", "stock_generated",
                           "r31_generated")], [1586, 1275, 1297, 67, 45, 7970998, 4104947])
        self.assertIn(r.scores(rows), (HERE / "README.md").read_text(encoding="utf8"))
        self.assertIn(r.breakdown(rows), (HERE / "METHODS.md").read_text(encoding="utf8"))
        self.assertEqual(r.rate(1, 30, True), "+3.33")
        self.assertEqual(r.rate(124, 128), "96.88")
        self.assertEqual(r.sign_test(3, 0), 0.25)
        self.assertEqual(r.sign_test(0, 0), 1.)

    def test_missing_row(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "fixture.csv"
            target.write_bytes((HERE / "results.csv").read_bytes().split(b"BFCL standard")[0])
            with self.assertRaises(ValueError):
                r.read(target)


class OfflineExample(unittest.TestCase):
    def test_default_off(self):
        with self.assertRaises(PermissionError):
            native.open_candidate(None, None, None, None)

    def exercise(self, extra=False):
        def done(value):
            return SimpleNamespace(result=lambda: value)
        observed = []
        def gate(stage, model, project, digest, evidence):
            self.assertEqual((model, project, digest), (v.MODEL, "mock", v.DIGEST))
            observed.append(stage)
            return True
        def start(base_model, lora_config, destination_project_id):
            self.assertEqual(base_model, v.MODEL)
            v.check_config(lora_config)
            urls = {native.FILE: SimpleNamespace(upload=lambda path: observed.append("fake"))}
            if extra:
                urls["unexpected"] = None
            return done(SimpleNamespace(urls=urls, upload_id=0))
        rest = SimpleNamespace(external_weights_upload_start=start,
                               external_weights_upload_finish=lambda x: done(SimpleNamespace(tinker_path="mock")))
        def restore(path, base_model):
            self.assertEqual((path, base_model), ("mock", v.MODEL))
            return done(SimpleNamespace(save_weights_and_get_sampling_client=lambda: done("fixture")))
        fake = SimpleNamespace(types=SimpleNamespace(LoraConfig=dict))
        service = SimpleNamespace(create_training_client_from_state=restore)
        with patch.dict(sys.modules, {"tinker": fake}), patch.object(native, "verify", return_value={}):
            self.assertEqual(native.open_candidate("mock", "mock", rest, service, authorize=gate), "fixture")
        self.assertEqual(observed, ["start","transfer","fake","finish","restore","snapshot","verify"])

    def test_disabled_route_with_fakes(self):
        self.exercise()

    def test_extra_file(self):
        with self.assertRaisesRegex(ValueError, "Unexpected upload"):
            self.exercise(True)


if __name__ == "__main__":
    unittest.main()
