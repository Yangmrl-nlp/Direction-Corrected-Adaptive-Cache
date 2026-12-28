#!/usr/bin/env python3
"""Paired DrawBench runner: fixed table presets, causal caches, no sampler edits."""

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
BASE = None
PRESETS = {
    "dense": {},
    "ours_slow": {"threshold": 0.1, "strength": 0.75, "ridge": 0.3},
    "ours_fast": {"threshold": 0.2, "strength": 0.75, "ridge": 0.3},
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    files = list((SOURCE / "ours/dcache").rglob("*.py"))
    return {str(p.relative_to(SOURCE)): sha(p) for p in sorted(files)}


def generate(args):
    if args.gpu is None:
        raise ValueError("--gpu is required for generate")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(SOURCE / "ours"))
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import FluxPipeline
    from dcache.general.stack import Control

    torch.set_num_threads(8)
    cfg = read(BASE / "config.json")
    items = read(BASE / "manifest.json")
    assert len(items) == 200
    manifest_hash = sha(BASE / "manifest.json")
    selected = [items[0], items[83]] if args.phase == "validate" else items
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f"gpu{args.gpu}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    hashes = source_hashes()
    versions = {
        k: importlib.metadata.version(k) for k in ("torch", "diffusers", "transformers")
    }
    status_file = root / f"status_gpu{args.gpu}.json"

    def status(phase, **kwargs):
        write(
            status_file,
            dict(
                phase=phase, pid=os.getpid(), gpu=args.gpu, time=time.time(), **kwargs
            ),
        )

    try:
        status("loading")
        pipe = FluxPipeline.from_pretrained(
            cfg["model"], torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)

        def invoke(item, steps=20, measure=False):
            callbacks = []

            def callback(p, step, timestep, kw):
                callbacks.append(step)
                assert bool(torch.isfinite(kw["latents"]).all()), (item["id"], step)
                return kw

            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(
                    item["prompt"],
                    num_inference_steps=steps,
                    height=cfg["height"],
                    width=cfg["width"],
                    guidance_scale=cfg["guidance"],
                    max_sequence_length=512,
                    generator=torch.Generator("cpu").manual_seed(item["seed"]),
                    callback_on_step_end=callback if measure else None,
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if measure:
                assert callbacks == list(range(20)), callbacks
            return result.images[0], elapsed

        warm = dict(prompt="A red apple on a wooden table.", seed=1729)
        invoke(warm, steps=2)
        adapter = None
        for method in args.methods.split(","):
            assert method in PRESETS
            if method == "dense":
                raise ValueError(
                    "Dense is supplied via --reference; do not include dense in --methods"
                )
            parameters = PRESETS[method]
            method_root = root / method
            protocol = dict(
                **{
                    k: v for k, v in cfg.items() if k not in ("runner_sha256", "method")
                },
                method=method,
                parameters=parameters,
                versions=versions,
                manifest_sha256=manifest_hash,
                source_hashes=hashes,
                runner_sha256=sha(__file__),
                reference=str(BASE),
                output_type="pil",
                gpu=args.gpu,
                count=200,
                finite_check="all step latents during validation only; no scoring/check callbacks in timed full generation",
                psnr_ssim_reference="paired dense generated RGB PNG, not ground truth",
            )
            existing = method_root / "config.json"
            if existing.exists():
                assert read(existing) == protocol, f"Changed protocol: {existing}"
            else:
                write(existing, protocol)
                write(method_root / "manifest.json", items)
            proof_path = method_root / "validation.json"
            if args.phase == "generate":
                proof = read(proof_path)
                assert proof["passed"] and proof["protocol"] == protocol
            adapter = Control(pipe, "flux")

            def reset(disabled=False):
                adapter.reset(
                    "stack_dynamic",
                    threshold=parameters["threshold"],
                    strength=parameters["strength"],
                    ridge=parameters["ridge"],
                )
                if disabled:
                    adapter.forced = set(range(20))
                    adapter.correct = False

            proofs = []
            try:
                for ordinal, item in enumerate(selected):
                    dest = method_root / "images" / item["id"]
                    if args.phase == "generate" and (dest / "complete.json").exists():
                        old = read(dest / "complete.json")
                        assert (
                            old["prompt"] == item["prompt"]
                            and old["seed"] == item["seed"]
                        )
                        assert old["image_sha256"] == sha(dest / "image.png")
                        if old.get("phase") == "generate":
                            continue
                    if args.phase == "validate":
                        status("checking_disabled", method=method, case=item["id"])
                        reset(disabled=True)
                        image, _ = invoke(item, measure=True)
                        with Image.open(
                            BASE / "images" / item["id"] / "image.png"
                        ) as ref:
                            equal = bool(
                                np.array_equal(np.asarray(image), np.asarray(ref))
                            )
                        proof = dict(id=item["id"], disabled_rgb_bitwise_equal=equal)
                        proofs.append(proof)
                        assert equal, (
                            f"{method}: disabled output differs from paired dense"
                        )
                    reset()
                    status(
                        "generating",
                        method=method,
                        case=item["id"],
                        completed=ordinal,
                        count=len(selected),
                        stage=args.phase,
                    )
                    torch.cuda.reset_peak_memory_stats()
                    print("START", args.phase, method, item["id"], flush=True)
                    image, elapsed = invoke(item, measure=args.phase == "validate")
                    image_path = dest / "image.png"
                    dest.mkdir(parents=True, exist_ok=True)
                    image.save(image_path)
                    record = dict(
                        **item,
                        method=method,
                        parameters=parameters,
                        phase=args.phase,
                        generation_s=elapsed,
                        image_sha256=sha(image_path),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                        denoising_steps=20,
                        validation_finite_latents=True,
                    )
                    record.update(
                        full_steps=[r["step"] for r in adapter.rows if r["full"]],
                        calibration_updates=len(adapter.calibration_events),
                        denoise_s=sum(r["seconds"] for r in adapter.rows),
                    )
                    write(dest / "steps.json", adapter.rows)
                    write(dest / "calibration_events.json", adapter.calibration_events)
                    write(dest / "complete.json", record)
                    print("COMPLETE", method, item["id"], round(elapsed, 3), flush=True)
                    if args.phase == "validate":
                        proofs[-1]["enabled_finite_latents"] = True
                if args.phase == "validate":
                    write(
                        proof_path, dict(passed=True, protocol=protocol, cases=proofs)
                    )
                else:
                    assert (
                        len(list((method_root / "images").glob("*/complete.json")))
                        == 200
                    )
                    write(
                        method_root / "generation_complete.json",
                        dict(count=200, completed_at=time.time()),
                    )
                status("method_complete", method=method, stage=args.phase)
            finally:
                if adapter:
                    adapter.close()
                    adapter = None
                gc.collect()
                torch.cuda.empty_cache()
        status("complete", stage=args.phase)
    except BaseException as e:
        status("failed", error=repr(e), stage=args.phase)
        raise


def fidelity(args):
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity

    root = Path(args.output)
    rows = []
    for item in read(root / "manifest.json"):
        path = root / "images" / item["id"]
        record = read(path / "complete.json")
        assert sha(path / "image.png") == record["image_sha256"]
        ref_path = BASE / "images" / item["id"] / "image.png"
        assert sha(ref_path) == read(ref_path.parent / "complete.json")["image_sha256"]
        with Image.open(path / "image.png") as im:
            x = np.asarray(im.convert("RGB"), dtype=np.float64) / 255
        with Image.open(ref_path) as im:
            y = np.asarray(im.convert("RGB"), dtype=np.float64) / 255
        mse = float(np.mean((x - y) ** 2))
        row = dict(
            **item,
            mse=mse,
            psnr=None if mse == 0 else -10 * math.log10(mse),
            ssim=float(structural_similarity(x, y, data_range=1, channel_axis=2)),
            exact_match=mse == 0,
        )
        rows.append(row)
    finite = [r["psnr"] for r in rows if r["psnr"] is not None]
    summary = dict(
        count=len(rows),
        psnr_finite_mean=statistics.mean(finite) if finite else None,
        psnr_finite_count=len(finite),
        psnr_exact_matches=len(rows) - len(finite),
        ssim=statistics.mean(r["ssim"] for r in rows),
        reference="paired dense generated images; fidelity, not GT quality",
        aggregation="per-image RGB MSE PSNR and skimage default per-channel SSIM; macro mean",
        status="complete" if len(rows) == 200 else "partial",
    )
    write(root / "metrics/fidelity.json", summary)
    write(root / "metrics/fidelity_per_image.json", rows)
    print("FIDELITY", summary, flush=True)


def table(args):
    root = Path(args.output)
    rows = []
    base_s = read(root / "dense/metrics/summary.json")["mean_generation_s"]
    metric_configs = [read(root / method / "metrics/config.json") for method in PRESETS]
    assert all(c == metric_configs[0] for c in metric_configs), (
        "Scoring protocols differ"
    )
    for method, parameters in PRESETS.items():
        m = read(root / method / "metrics/summary.json")
        f = read(root / method / "metrics/fidelity.json")
        assert (
            m["status"] == f["status"] == "complete" and m["count"] == f["count"] == 200
        )
        rows.append(
            dict(
                method=method,
                parameters=parameters,
                latency_s=m["mean_generation_s"],
                speedup=base_s / m["mean_generation_s"],
                image_reward=m["image_reward"],
                clipscore=m["clipscore"],
                clip_vitl14_cosine_x100=m["clip_cosine_x100"],
                psnr_dense_reference=f["psnr_finite_mean"],
                ssim_dense_reference=f["ssim"],
            )
        )
    write(root / "results/summary.json", rows)
    body = "| Method | Parameters | Latency (s) | Speedup | ImageReward | CLIP L/14 ×100 | PSNR vs Dense | SSIM vs Dense |\n"
    body += "|---|---|---:|---:|---:|---:|---:|---:|\n"
    for r in rows:
        psnr = (
            "--"
            if r["psnr_dense_reference"] is None
            else f"{r['psnr_dense_reference']:.2f}"
        )
        body += (
            f"| {r['method']} | `{json.dumps(r['parameters'])}` | {r['latency_s']:.3f} | "
            f"{r['speedup']:.2f}× | {r['image_reward']:.4f} | {r['clip_vitl14_cosine_x100']:.2f} | "
            f"{psnr} | {r['ssim_dense_reference']:.4f} |\n"
        )
    (root / "results/table.md").write_text(body)
    labels = {
        "dense": r"Base (20 steps)",
        "ours_slow": r"DCA$^2$ (Ours, Slow, $\theta=0.1$)",
        "ours_fast": r"DCA$^2$ (Ours, Fast, $\theta=0.2$)",
    }
    tex = [
        r"% Requires booktabs, multirow, adjustbox, xcolor[table]; define oursblue.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Text-to-image generation on DrawBench (200 prompts), using 20 sampling steps. "
        r"Latency includes text encoding, denoising and VAE decoding; loading and image export are excluded. "
        r"CLIP is OpenAI ViT-L/14 cosine similarity multiplied by 100. "
        r"PSNR and SSIM measure fidelity to the paired Base-generated image, not ground truth. "
        r"FLOPs are unavailable.}",
        r"\label{tab:drawbench}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Model & Method & Latency (s)$\downarrow$ & FLOPs (T)$\downarrow$ & ImageReward$\uparrow$ & CLIP$\uparrow$ & PSNR$\uparrow$ & SSIM$\uparrow$ \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        psnr = (
            "--"
            if r["psnr_dense_reference"] is None
            else f"{r['psnr_dense_reference']:.2f}"
        )
        model = r"\multirow{3}{*}{FLUX.1-dev}" if i == 0 else ""
        if r["method"].startswith("ours_"):
            tex.append(r"\rowcolor{oursblue}")
        tex.append(
            f"{model} & {labels[r['method']]} & {r['latency_s']:.2f} ({r['speedup']:.2f}$\\times$) "
            f"& -- & {r['image_reward']:.4f} & {r['clip_vitl14_cosine_x100']:.2f} & {psnr} & {r['ssim_dense_reference']:.4f} "
            + r"\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"]
    (root / "results/table.tex").write_text("\n".join(tex) + "\n")
    print(body)


def prepare(args):
    root = Path(args.output)
    dest = root / "dense"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "config.json"):
        path = dest / name
        value = read(BASE / name)
        if path.exists():
            assert read(path) == value
        else:
            write(path, value)
    link = dest / "images"
    if link.exists():
        assert link.resolve() == (BASE / "images").resolve()
    else:
        link.symlink_to(BASE / "images", target_is_directory=True)
    write(
        root / "experiment_plan.json",
        dict(
            presets=PRESETS,
            reference=str(BASE),
            manifest_sha256=sha(BASE / "manifest.json"),
            count=200,
            ours_additional_settings="forced real steps 0-4 and 19; calibration strength=0.75; ridge coefficient kappa=0.3; all-row affine correction on refresh",
            clip="OpenAI ViT-L/14 raw cosine x100; also report CLIPScore=2.5*max(cosine,0)",
            fidelity="paired dense-generated images, not dataset ground truth",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "generate", "fidelity", "table"])
    p.add_argument("--output", required=True)
    p.add_argument(
        "--reference",
        required=True,
        help="Dense reference run containing config.json, manifest.json and images/",
    )
    p.add_argument("--gpu", type=int)
    p.add_argument("--methods", default="ours_slow,ours_fast")
    p.add_argument("--phase", choices=["validate", "generate"], default="validate")
    a = p.parse_args()
    global BASE
    BASE = Path(a.reference).expanduser().resolve()
    if not BASE.is_dir():
        p.error(f"reference directory does not exist: {BASE}")
    if not SOURCE.is_dir():
        p.error(f"benchmark source directory missing: {SOURCE}")
    globals()[a.action](a)


if __name__ == "__main__":
    main()
