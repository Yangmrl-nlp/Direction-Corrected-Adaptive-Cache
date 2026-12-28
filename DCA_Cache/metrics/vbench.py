"""Same official VBench runtime/questions/aggregation as the paired dense run."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from ..datasets import load_manifest
from .io import assert_case, digest, identity, save
from .vbench_common import dimension_score, expected_records, summarize


ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--method",
        choices=["stack_dynamic", "dense", "dense_native"],
        default="stack_dynamic",
    )
    p.add_argument("--runtime-root", type=Path, required=True)
    p.add_argument("--vbench-repo", type=Path, required=True)
    p.add_argument("--eval-python", default=sys.executable)
    p.add_argument("--gpu", type=int, choices=range(8), required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--judge-seed", type=int, default=42)
    a = p.parse_args()
    a.root = a.root.resolve()
    pins = json.loads((ROOT / "configs/vbench_sources.json").read_text())
    for relative, expected_hash in pins.items():
        source = a.vbench_repo / relative
        if not source.is_file() or digest(source) != expected_hash:
            raise ValueError(
                f"VBench source differs from the pinned release: {relative}"
            )
    helpers = {
        name: digest(Path(__file__).parent / name)
        for name in ["vbench.py", "vbench_common.py", "vbench_runtime.py"]
    }
    full = json.loads((ROOT / "manifests/vbench2.json").read_text())
    cases = load_manifest(a.manifest, a.seed)
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Empty or duplicate VBench selection")
    lookup = {c["id"]: c for c in full}
    if any(
        {k: v for k, v in c.items() if k != "seed"} != lookup.get(c["id"])
        for c in cases
    ):
        raise ValueError("VBench case changed relative to official prompt manifest")
    ids = {c["id"] for c in cases}
    prompts = {c["original_prompt"] for c in cases}
    for c in full:
        if c["original_prompt"] in prompts and c["id"] not in ids:
            raise ValueError(
                "Incomplete seed group: need all 3 seeds, or all 20 Diversity seeds"
            )
    metadata = json.loads((ROOT / "manifests/vbench2_metadata.json").read_text())
    expected = {d: v for d, v in expected_records(cases).items() if v}
    root = a.root / "evaluation" / a.method
    names = {c["filename"]: c for c in cases}
    media_hashes = {}
    for c in cases:
        source = a.root / "cases" / c["id"] / a.method
        assert_case(json.loads((source.parent / "item.json").read_text()), c)
        record = json.loads((source / "complete.json").read_text())
        if "prompt" in record:
            assert_case(record, c)
        if digest(source / "video.mp4") != record.get(
            "media_sha256", record.get("mp4_sha256")
        ):
            raise ValueError("Unverified generation output")
        media_hashes[c["id"]] = digest(source / "video.mp4")
        for dim in c["dimensions"]:
            if dim != "Diversity" and c["seed_index"] >= 3:
                continue
            link = root / "videos" / dim / c["filename"]
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() and link.resolve() != (source / "video.mp4").resolve():
                raise ValueError("Stale evaluator link points to another run")
            if not link.exists():
                link.symlink_to(source / "video.mp4")
    all_rows = {}
    for dim, wanted in expected.items():
        dest = root / "judges" / dim
        chosen = [
            r for r in metadata if r["prompt_en"] in prompts and dim in r["dimension"]
        ]
        path = dest / "metadata.json"
        save(path, chosen)
        if a.prepare_only:
            continue
        result = dest / "subset_eval_results.json"
        accepted = dest / "accepted.json"
        input_hash = identity(
            dict(
                media={k: media_hashes[k] for k in sorted(wanted)},
                helpers=helpers,
                judge_seed=a.judge_seed,
            )
        )
        if not accepted.exists():
            command = [
                a.eval_python,
                str(Path(__file__).with_name("vbench_runtime.py")),
                "--seed",
                str(a.judge_seed),
                "--videos",
                str(root / "videos" / dim),
                "--runtime-root",
                str(a.runtime_root.resolve()),
                "--vbench-repo",
                str(a.vbench_repo.resolve()),
                "--metadata",
                str(path),
                "--output",
                str(dest),
                "--dimension",
                dim,
                "--gpu",
                str(a.gpu),
            ]
            started = time.time()
            with (dest / "evaluation.log").open("w") as log:
                rc = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
            if rc or "Error processing video:" in (dest / "evaluation.log").read_text(
                errors="replace"
            ):
                raise RuntimeError(
                    f"Official judge failed: {dim}; do not treat errors as passing scores"
                )
            score, rows = json.loads(result.read_text())[dim]
            normalized = [
                dict(r, case_id=names[Path(r["video_path"]).name]["id"]) for r in rows
            ]
            actual = [r["case_id"] for r in normalized]
            if len(actual) != len(set(actual)) or set(actual) != set(wanted):
                raise ValueError(f"Judge coverage differs: {dim}")
            derived = dimension_score(dim, normalized)
            if derived is None or abs(derived - score) > 1e-8:
                raise ValueError(f"Official aggregate mismatch: {dim}")
            save(
                accepted,
                dict(
                    records=normalized,
                    score=score,
                    seconds=time.time() - started,
                    metadata_sha256=digest(path),
                    result_sha256=digest(result),
                    input_sha256=input_hash,
                ),
            )
        value = json.loads(accepted.read_text())
        if (
            value["metadata_sha256"] != digest(path)
            or value["result_sha256"] != digest(result)
            or value.get("input_sha256") != input_hash
        ):
            raise ValueError("Previously scored metadata/result changed")
        all_rows[dim] = value["records"]
    if not a.prepare_only:
        summary = summarize(all_rows, expected)
        save(
            root / "RESULTS.json",
            dict(
                summary,
                videos=len(cases),
                full_suite=len(cases) == 3209,
                label=(
                    "Official full VBench 2.0"
                    if len(cases) == 3209
                    else "Selected official prompt groups; not a full-suite paper-table score"
                ),
                evaluation_helpers=helpers,
            ),
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
