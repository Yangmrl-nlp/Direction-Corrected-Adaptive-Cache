"""Regression checks for manifest handling, CLI presets and safe resumption."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from DCA_Cache.config import ROOT, digest, write_json
from DCA_Cache.datasets import load_manifest
from DCA_Cache.general.stack_experiment import verify_completed
from DCA_Cache.metrics.fidelity import psnr_from_mse


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"

    def cli(self, *cmd, check=True):
        return subprocess.run(
            cmd,
            cwd=ROOT,
            check=check,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHON": sys.executable},
        )

    def test_explicit_seed_and_sharding(self):
        cases = [dict(id=str(i), prompt="sky", seed_index=i) for i in range(5)]
        cases[3]["seed"] = 120
        write_json(self.manifest, cases)
        self.cli(
            sys.executable,
            "run.py",
            "shard",
            "--manifest",
            self.manifest,
            "--shards",
            "2",
            "--output",
            self.root,
        )
        shards = [load_manifest(self.root / f"shard_{i}.json") for i in range(2)]
        self.assertEqual(
            [[row["seed"] for row in shard] for shard in shards],
            [[42, 44, 46], [43, 120]],
        )
        self.assertEqual(sorted(row["id"] for s in shards for row in s), list("01234"))

    def test_malformed_manifests(self):
        valid = {"id": "x", "prompt": "a"}
        for data in [
            [],
            [valid, valid],
            [None],
            [{}],
            [dict(valid, seed=True)],
            [dict(valid, seed_index="a")],
            [dict(valid, id="../x")],
            [dict(valid, id="..")],
            [dict(valid, id="a\\b")],
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                write_json(self.manifest, data)
                load_manifest(self.manifest)

    def test_wrapper_defaults(self):
        for backend, devices, theta in [
            ("flux", "0", 0.2),
            ("wan", "1", 0.2),
            ("h3", "1,2", 0.2),
            ("hunyuan", "2,3", 0.3),
        ]:
            with self.subTest(backend=backend):
                command = (
                    ["scripts/run_coco2017.sh", "generate"]
                    if backend == "flux"
                    else ["scripts/run_vbench2.sh", "generate", backend]
                )
                result = self.cli(
                    *command,
                    "--model-path",
                    "models/example",
                    "--native-repo",
                    "third_party/example",
                    "--gpus",
                    devices,
                    "--output",
                    self.root / "out",
                    "--dry-run",
                )
                config = json.loads(result.stdout)
                self.assertEqual(config["backend"], backend)
                self.assertEqual(config["threshold"], theta)
                self.assertEqual(config["modes"], ["dense", "stack_dynamic"])
                self.assertEqual(
                    config["case_count"], 5000 if backend == "flux" else 3209
                )
                self.assertEqual(
                    config["forced_full"], [0, 1, 2, 3, 4] if backend == "h3" else None
                )
                self.assertFalse((self.root / "out").exists())

    def test_preset_override(self):
        result = self.cli(
            "scripts/run_vbench2.sh",
            "generate",
            "h3",
            "--model-path",
            "weights",
            "--gpus",
            "0,1",
            "--preset",
            "h3_quality",
            "--strength",
            "0.5",
            "--cases",
            "vb2_0000_00",
            "--output",
            self.root,
            "--dry-run",
        )
        config = json.loads(result.stdout)
        self.assertEqual(config["case_count"], 1)
        self.assertEqual(config["strength"], 0.5)
        self.assertEqual(config["threshold"], 0.1)
        self.assertEqual(config["forced_full"], [0, 1, 2, 3, 18])

    def test_invalid_options_fail_before_inference(self):
        for flag, value in [
            ("--cases", "missing"),
            ("--gpus", "0,00"),
            ("--strength", "nan"),
            ("--ridge", "0"),
            ("--threshold", "inf"),
            ("--modes", "dense,dense"),
            ("--forced-full", "1,18"),
            ("--preset", "wan_fast"),
        ]:
            with self.subTest(flag=flag):
                result = self.cli(
                    "scripts/run_vbench2.sh",
                    "generate",
                    "h3",
                    "--model-path",
                    "weights",
                    "--gpus",
                    "0,1",
                    "--output",
                    self.root,
                    flag,
                    value,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("error:", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_resume(self):
        config = self.root / "config.json"
        media = self.root / "image.png"
        media.write_bytes(b"example")
        write_json(config, dict(backend="flux", code_hash="v1", threshold=0.2))
        write_json(
            self.root / "complete.json",
            dict(config_sha256=digest(config), media_sha256=digest(media)),
        )
        verify_completed(self.root, {"threshold": 0.2}, "v1")
        with self.assertRaisesRegex(ValueError, "threshold"):
            verify_completed(self.root, {"threshold": 0.1}, "v1")
        with self.assertRaisesRegex(ValueError, "Source"):
            verify_completed(self.root, {}, "v2")
        media.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "media"):
            verify_completed(self.root, {}, "v1")
        write_json(config, {})
        with self.assertRaisesRegex(ValueError, "configuration"):
            verify_completed(self.root, {}, "v1")

    def test_psnr(self):
        self.assertIsNone(psnr_from_mse(0))
        self.assertAlmostEqual(psnr_from_mse(0.001), 30)
        with self.assertRaises(ValueError):
            psnr_from_mse(float("nan"))
