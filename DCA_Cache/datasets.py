"""Validated benchmark manifests and deterministic, disjoint sharding."""

import argparse
import json
from pathlib import Path
from .config import write_json


def load_manifest(path, default_seed=42):
    items = json.loads(Path(path).read_text())
    if not isinstance(items, list) or not items:
        raise ValueError("Manifest must be a nonempty list")
    ids = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} must be an object")
        cid = item.get("id")
        if (
            not isinstance(cid, str)
            or not cid
            or Path(cid).name != cid
            or cid in (".", "..")
            or "\x00" in cid
            or "\\" in cid
        ):
            raise ValueError(f"Unsafe case ID at entry {index}")
        if cid in ids:
            raise ValueError(f"Duplicate case ID: {cid}")
        ids.add(cid)
        if "seed" not in item:
            offset = item.get("seed_index", 0)
            if type(offset) is not int:
                raise ValueError(f"Expected integer seed_index for {cid}")
            item["seed"] = default_seed + offset
        if not isinstance(item.get("prompt"), str) or type(item["seed"]) is not int:
            raise ValueError(f"Expected a string prompt and integer seed for {cid}")
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    items = load_manifest(a.manifest, a.seed)
    if not 1 <= a.shards <= len(items):
        p.error("shards must be between 1 and the case count")
    for i in range(a.shards):
        write_json(a.output / f"shard_{i}.json", items[i :: a.shards])
    print(f"{len(items)} cases split into {a.shards} disjoint generation manifests")
