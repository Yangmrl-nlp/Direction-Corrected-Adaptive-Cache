"""Paired all-frame fidelity: overall RGB MSE before PSNR, then case macro."""

import argparse
import itertools
import math
import os
import statistics
import time
from pathlib import Path
from ..config import digest, read_json, write_json
from ..datasets import load_manifest

PROTOCOL = "rgb-overall-mse-v1; all frames; SSIM gaussian1.5 population; LPIPS alex0.1"


def psnr_from_mse(mse):
    if mse < 0 or not math.isfinite(mse):
        raise ValueError("MSE must be finite and nonnegative")
    return None if mse == 0 else -10 * math.log10(mse)


def frames(path):
    import numpy as np

    if path.suffix == ".png":
        from PIL import Image

        with Image.open(path) as im:
            yield np.asarray(im.convert("RGB"))
    else:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path))
        try:
            yield from reader
        finally:
            reader.close()


def verified_pair(root, reference, item, method):
    dest = root / "cases" / item["id"] / method
    base = reference / "cases" / item["id"] / "dense"
    configs = [read_json(p / "config.json") for p in (dest, base)]
    for cfg in configs:
        for key in ("id", "prompt", "seed"):
            if cfg.get(key) != item[key]:
                raise ValueError(f"Pair identity mismatch: {item['id']}/{key}")
    for key in (
        "backend",
        "steps",
        "width",
        "height",
        "frames",
        "fps",
        "guidance",
        "shift",
        "solver",
        "max_sequence_length",
    ):
        if configs[0].get(key) != configs[1].get(key):
            raise ValueError(f"Pair protocol mismatch: {key}")
    name = "image.png" if configs[0]["backend"] == "flux" else "video.mp4"
    paths = [p / name for p in (dest, base)]
    records = [read_json(p / "complete.json") for p in (dest, base)]
    hashes = [digest(p) for p in paths]
    for sha, record in zip(hashes, records):
        if sha != record.get("media_sha256"):
            raise ValueError("Media hash differs from completion record")
    return dest, paths, records, hashes, configs[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import numpy as np
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(4)
    perceptual = lpips.LPIPS(net="alex", version="0.1").eval().to(a.device)
    started = time.perf_counter()
    rows = []
    for item in load_manifest(a.manifest, a.seed):
        dest, paths, records, hashes, cfg = verified_pair(
            a.root, a.reference, item, "stack_dynamic"
        )
        output = dest / "paired_metrics.json"
        if output.exists():
            old = read_json(output)
            if old.get("protocol") != PROTOCOL or old.get("media_hashes") != hashes:
                raise ValueError(
                    "Existing metric belongs to different media or protocol"
                )
            rows.append(old)
            continue
        total = 0.0
        elements = 0
        ss = []
        lp = []
        for x, y in itertools.zip_longest(frames(paths[0]), frames(paths[1])):
            if x is None or y is None or x.shape != y.shape:
                raise ValueError("Frame counts/shapes differ; truncation is prohibited")

            dtype = np.float64 if cfg["backend"] == "flux" else np.float32
            x = x.astype(dtype) / 255.0
            y = y.astype(dtype) / 255.0
            total += float(np.square(x.astype(np.float64) - y.astype(np.float64)).sum())
            elements += x.size
            ss.append(
                float(
                    structural_similarity(
                        x,
                        y,
                        data_range=1.0,
                        channel_axis=2,
                        gaussian_weights=True,
                        sigma=1.5,
                        use_sample_covariance=False,
                    )
                )
            )
            with torch.inference_mode():
                tx = (
                    torch.from_numpy(x.astype("float32"))
                    .permute(2, 0, 1)[None]
                    .to(a.device)
                    * 2
                    - 1
                )
                ty = (
                    torch.from_numpy(y.astype("float32"))
                    .permute(2, 0, 1)[None]
                    .to(a.device)
                    * 2
                    - 1
                )
                lp.append(float(perceptual(tx, ty)))
        expected = 1 if cfg["backend"] == "flux" else cfg["frames"]
        if len(ss) != expected:
            raise ValueError("Decoded frame count differs from protocol")
        mse = total / elements
        row = dict(
            id=item["id"],
            mse=mse,
            psnr=psnr_from_mse(mse),
            ssim=statistics.mean(ss),
            lpips=statistics.mean(lp),
            frames=len(ss),
            media_hashes=hashes,
            protocol=PROTOCOL,
            generation_s=records[0]["generation_s"],
            dense_generation_s=records[1]["generation_s"],
        )
        write_json(output, row)
        rows.append(row)
    summary = {
        k: statistics.mean(row[k] for row in rows)
        for k in ("ssim", "lpips", "generation_s")
    }
    summary["psnr"] = (
        None
        if any(row["psnr"] is None for row in rows)
        else statistics.mean(row["psnr"] for row in rows)
    )
    summary["generation_speedup"] = sum(
        row["dense_generation_s"] for row in rows
    ) / sum(row["generation_s"] for row in rows)
    write_json(
        a.root / "analysis/fidelity.json",
        dict(
            complete=True,
            n=len(rows),
            summary=summary,
            rows=rows,
            protocol=PROTOCOL,
            psnr_infinity_policy="null means positive infinity; no finite cap",
            evaluation_s=time.perf_counter() - started,
        ),
    )
    print(summary)
