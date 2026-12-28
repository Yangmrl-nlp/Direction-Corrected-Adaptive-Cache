"""Independent result coverage, source/media integrity and aggregate checks."""

import argparse
import math
import statistics
from pathlib import Path
from .config import read_json, write_json, digest
from .datasets import load_manifest
from .metrics.fidelity import verified_pair, psnr_from_mse, PROTOCOL
from .metrics.vbench_common import expected_records, summarize


def equal(a, b):
    return (
        a is None
        and b is None
        or a is not None
        and b is not None
        and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    items = load_manifest(a.manifest, a.seed)
    result = read_json(a.root / "analysis/fidelity.json")
    rows = result["rows"]
    if len(rows) != len(items) or {r["id"] for r in rows} != {i["id"] for i in items}:
        raise ValueError("Fidelity coverage mismatch")
    lookup = {row["id"]: row for row in rows}
    sources = set()
    for item in items:
        dest, paths, recs, hashes, cfg = verified_pair(
            a.root, a.reference, item, "stack_dynamic"
        )
        row = lookup[item["id"]]
        if row["media_hashes"] != hashes or row["protocol"] != PROTOCOL:
            raise ValueError("Metric provenance mismatch")
        if not equal(row["psnr"], psnr_from_mse(row["mse"])):
            raise ValueError("Primary PSNR mismatch")
        if recs[0]["config_sha256"] != digest(dest / "config.json"):
            raise ValueError("Configuration changed")
        sources.add(cfg["code_hash"])
    for key in ("ssim", "lpips", "generation_s", "psnr"):
        expected = (
            None
            if any(r[key] is None for r in rows)
            else statistics.mean(r[key] for r in rows)
        )
        if not equal(expected, result["summary"][key]):
            raise ValueError(f"Aggregate mismatch: {key}")
    artifacts = [a.root / "analysis/fidelity.json"]
    if cfg["backend"] != "flux":
        expected = expected_records(items)
        v = a.root / "evaluation/stack_dynamic"
        accepted = {
            d: read_json(v / "judges" / d / "accepted.json")
            for d, ids in expected.items()
            if ids
        }
        for d, rec in accepted.items():
            if rec["result_sha256"] != digest(
                v / "judges" / d / "subset_eval_results.json"
            ):
                raise ValueError("Judge result changed")
            if rec["metadata_sha256"] != digest(v / "judges" / d / "metadata.json"):
                raise ValueError("Judge metadata changed")
        derived = summarize(
            {d: rec["records"] for d, rec in accepted.items()},
            {d: ids for d, ids in expected.items() if ids},
        )
        scored = read_json(v / "RESULTS.json")
        for key in ("dimensions", "categories", "total", "coverage"):
            if derived[key] != scored[key]:
                raise ValueError(f"VBench aggregate mismatch: {key}")
        for item in items:
            for dim in item["dimensions"]:
                if dim != "Diversity" and item["seed_index"] >= 3:
                    continue
                link = v / "videos" / dim / item["filename"]
                source = a.root / "cases" / item["id"] / "stack_dynamic/video.mp4"
                if not link.is_file() or link.resolve() != source.resolve():
                    raise ValueError("Evaluation link mismatch")
        artifacts.append(v / "RESULTS.json")
    else:
        for metric in ("clip", "imagereward"):
            path = a.root / f"analysis/{metric}.json"
            scored = read_json(path)
            if len(scored["rows"]) != len(items) or {
                r["id"] for r in scored["rows"]
            } != set(lookup):
                raise ValueError("COCO coverage mismatch")
            if not equal(
                scored["mean"], statistics.mean(r["score"] for r in scored["rows"])
            ):
                raise ValueError("COCO aggregate mismatch")
            for row in scored["rows"]:
                if row["media_sha256"] != lookup[row["id"]]["media_hashes"][0]:
                    raise ValueError("COCO media mismatch")
            artifacts.append(path)
    write_json(
        a.root / "independent_audit.json",
        dict(
            passed=True,
            n=len(items),
            source_hashes=sorted(sources),
            manifest_sha256=digest(a.manifest),
            artifacts={str(p): digest(p) for p in artifacts},
            scope="Independent coverage, hashes and aggregate recomputation; no new inference; FLOPs not inferred from timing",
        ),
    )
