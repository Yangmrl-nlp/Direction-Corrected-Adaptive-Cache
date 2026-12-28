"""Resolve generation presets and validate a run before importing CUDA libraries."""

import argparse
import math
from pathlib import Path

from ..config import ROOT, read_json
from ..datasets import load_manifest


def parse_options(argv=None):
    presets = read_json(ROOT / "configs/main_presets.json")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["h3", "wan", "flux", "hunyuan"])
    p.add_argument(
        "--preset", choices=sorted(presets), help="Explicit flags take precedence"
    )
    p.add_argument("--model-path", required=True)
    p.add_argument("--native-repo", help="Official Wan2.1 or HunyuanVideo checkout")
    p.add_argument("--save-tensors", action="store_true")
    p.add_argument("--gpus", required=True, help="Comma-separated physical GPU IDs")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", default="all", help="Comma-separated manifest IDs or all")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--observation-seed", type=int, default=42)
    p.add_argument("--modes", default="stack_dynamic")
    p.add_argument("--ridge", type=float, help="Variance-normalized ridge coefficient")
    p.add_argument("--strength", type=float, help="Full-cache calibration gain")
    p.add_argument(
        "--threshold",
        type=float,
        help="Refresh threshold (default 0.1 without a preset)",
    )
    p.add_argument("--calibration-start", type=int, choices=[2, 3, 4])
    guards = p.add_mutually_exclusive_group()
    guards.add_argument("--forced-full", help="H3 refresh steps, including 0 and 1")
    guards.add_argument("--forced-prefix", type=int, choices=[2, 3, 4, 5])
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate options and manifest without loading weights or creating outputs",
    )
    args = p.parse_args(argv)

    preset = presets.get(args.preset, {})
    args.backend = args.backend or preset.get("backend")
    if not args.backend:
        p.error("provide --backend or --preset")
    if preset and args.backend != preset["backend"]:
        p.error("--preset does not match --backend")
    if args.backend in ("hunyuan", "wan") and not args.native_repo:
        p.error(f"--native-repo is required for {args.backend}")
    defaults = dict(threshold=0.1, strength=0.75, ridge=0.3, calibration_start=4)
    for name, default in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, preset.get(name, default))

    if not math.isfinite(args.threshold) or args.threshold <= 0:
        p.error("--threshold must be finite and positive")
    if not 0 < args.ridge <= 10:
        p.error("--ridge must be in (0, 10]")
    if not 0 <= args.strength <= 16:
        p.error("--strength must be in [0, 16]")
    if args.backend != "h3":
        if (
            args.forced_full is not None
            or args.forced_prefix not in (None, 5)
            or args.calibration_start != 4
        ):
            p.error("custom refresh steps and calibration start require --backend h3")
    else:
        if args.forced_full is not None:
            try:
                args.forced_full = sorted(set(map(int, args.forced_full.split(","))))
            except ValueError:
                p.error("--forced-full must contain comma-separated integers")
        elif args.forced_prefix is not None:
            args.forced_full = [*range(args.forced_prefix), 18]
        else:
            args.forced_full = preset.get("forced_full") or [0, 1, 2, 3, 4, 18]
        if not {0, 1}.issubset(args.forced_full) or not all(
            0 <= x < 19 for x in args.forced_full
        ):
            p.error("--forced-full must include 0 and 1 and use steps 0 through 18")

    devices = args.gpus.split(",")
    if any(not d.isascii() or not d.isdigit() for d in devices) or len(
        set(map(int, devices))
    ) != len(devices):
        p.error("--gpus must contain distinct nonnegative physical device IDs")
    if len(devices) != (2 if args.backend in ("h3", "hunyuan") else 1):
        p.error("H3 and Hunyuan require two GPUs, FLUX and Wan require one")
    args.modes = args.modes.split(",")
    if len(set(args.modes)) != len(args.modes) or not set(args.modes) <= {
        "dense_native",
        "dense",
        "stack_dynamic",
    }:
        p.error("choose distinct modes from dense_native, dense, stack_dynamic")
    try:
        items = load_manifest(args.manifest, args.seed)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.cases != "all":
        selected = set(args.cases.split(","))
        missing = selected - {i["id"] for i in items}
        if missing:
            p.error(f"unknown case IDs: {sorted(missing)}")
        items = [i for i in items if i["id"] in selected]
    return args, items
