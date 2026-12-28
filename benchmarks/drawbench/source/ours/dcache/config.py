"""Configuration validation and reproducibility helpers (no GPU imports)."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def source_hash():
    files = [ROOT / "run.py"] + sorted((ROOT / "dcache").rglob("*.py"))
    return fingerprint(
        {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        }
    )


def load_inputs(manifest, presets, cases, modes):
    items = read_json(manifest)
    available = {x["id"]: x for x in items}
    if len(available) != len(items):
        raise ValueError("Duplicate case IDs")
    for x in items:
        if not x["id"] or Path(x["id"]).name != x["id"] or x["id"] in [".", ".."]:
            raise ValueError("Case IDs must be safe single directory names")
        if not isinstance(x["prompt"], str) or not isinstance(x["seed"], int):
            raise ValueError("Each case needs prompt:string and seed:int")
    selected = list(available) if cases == "all" else cases.split(",")
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate requested cases")
    configs = read_json(presets)
    requested = modes.split(",")
    if len(requested) != len(set(requested)):
        raise ValueError("Duplicate requested modes")
    for mode in requested:
        validate_preset(configs[mode])
    return [available[x] for x in selected], {m: configs[m] for m in requested}


def validate_preset(cfg):
    band = cfg["band"]
    if band and (len(band) != 2 or not 0 <= band[0] <= band[1] < 50):
        raise ValueError("H3 cache band must lie in blocks 0..49")
    if cfg["full"] != "all":
        full = cfg["full"]
        if full != sorted(set(full)) or not all(0 <= x < 19 for x in full):
            raise ValueError("Full call indices must be sorted unique values in 0..18")
        if not {0, 1, 18}.issubset(full):
            raise ValueError(
                "Current predictors require initial anchors 0,1 and final call18"
            )
    if cfg.get("risk_scheduler"):
        if (
            cfg.get("feedback")
            or cfg.get("adaptive_steps")
            or cfg.get("structure_probe")
        ):
            raise ValueError(
                "Risk scheduler cannot mix with other scheduling or offline truth probes"
            )
        if cfg.get("variant") != "gate_preadd" or cfg["band"] != [1, 48]:
            raise ValueError(
                "H3 risk scheduler requires the preserved gate/preadd implementation"
            )
        if cfg["risk_scheduler"]["threshold"] <= 0:
            raise ValueError("Risk threshold must be positive")
    if cfg.get("front_observe"):
        if (
            cfg.get("risk_scheduler")
            or cfg.get("feedback")
            or cfg.get("adaptive_steps")
            or cfg.get("structure_probe")
        ):
            raise ValueError(
                "Front observer cannot mix with another scheduler or offline truth probes"
            )
        if cfg.get("variant") != "gate_preadd" or cfg["band"] != [1, 48]:
            raise ValueError(
                "H3 front observer requires the preserved gate/preadd implementation and a real first block"
            )
    if cfg.get("front_threshold") is not None:
        threshold = cfg["front_threshold"]
        if (
            not cfg.get("front_observe")
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError(
                "Front threshold requires a front observer and must be finite and positive"
            )
        if cfg["full"] != [0, 1, 2, 3, 4, 18]:
            raise ValueError(
                "Dynamic front presets specify only calibration and final guards"
            )
    if cfg.get("feedback") and cfg.get("adaptive_steps"):
        raise ValueError("Select one adaptive controller")
    if cfg.get("feedback") or cfg.get("adaptive_steps"):
        if cfg["full"] != [0, 1, 2, 3, 4, 18]:
            raise ValueError(
                "Current adaptive controller reserves one extra call in 8..14"
            )
