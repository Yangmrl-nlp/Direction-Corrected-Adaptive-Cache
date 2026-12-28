"""Paired full-resolution RGB fidelity; no compressed images enter metrics."""

import math
import statistics
from pathlib import Path
from ..config import read_json, write_json


def evaluate(args):
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(args.metric_threads)
    root = Path(args.output)
    net = lpips.LPIPS(net="alex", version="0.1").eval()
    rows = []
    for p in sorted(root.glob("*/*/complete.json")):
        path = p.parent
        if path.name in ("dense", "audit", "fixed_diagnostic"):
            continue
        ref = path.parent / "dense"
        cfg, bcfg = read_json(path / "config.json"), read_json(ref / "config.json")
        for key in (
            "model",
            "prompt",
            "seed",
            "steps",
            "width",
            "height",
            "guidance",
            "max_sequence_length",
            "dtype",
        ):
            assert cfg[key] == bcfg[key], (path, key)
        c, b = read_json(p), read_json(ref / "complete.json")
        x = torch.load(path / "image.pt", weights_only=True).float()
        y = torch.load(ref / "image.pt", weights_only=True).float()
        assert x.shape == y.shape and x.isfinite().all()
        mse = float((x.double() - y.double()).square().mean())
        with torch.inference_mode():
            lp = float(net(x * 2 - 1, y * 2 - 1).mean())
        ss = float(
            structural_similarity(
                x[0].permute(1, 2, 0).numpy(),
                y[0].permute(1, 2, 0).numpy(),
                data_range=1.0,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
        row = dict(
            case=path.parent.name,
            mode=path.name,
            psnr=-10 * math.log10(max(mse, 1e-30)),
            ssim=ss,
            lpips=lp,
            base_s=b["generation_s"],
            generation_s=c["generation_s"],
            speedup=b["generation_s"] / c["generation_s"],
            base_denoise_s=b["denoise_s"],
            denoise_s=c["denoise_s"],
            denoise_speedup=b["denoise_s"] / c["denoise_s"],
            full_steps=c["full_steps"],
            full_blocks=c["full_block_evaluations"],
        )
        write_json(path / "metrics.json", row)
        rows.append(row)
        print("METRIC", row, flush=True)
    aggregates = []
    for mode in sorted({r["mode"] for r in rows}):
        rr = [r for r in rows if r["mode"] == mode]
        aggregates.append(
            dict(
                mode=mode,
                n=len(rr),
                speedup=sum(r["base_s"] for r in rr)
                / sum(r["generation_s"] for r in rr),
                denoise_speedup=sum(r["base_denoise_s"] for r in rr)
                / sum(r["denoise_s"] for r in rr),
                mean_full_steps=statistics.mean(len(r["full_steps"]) for r in rr),
                **{
                    k: statistics.mean(r[k] for r in rr)
                    for k in ("psnr", "ssim", "lpips")
                },
            )
        )
    write_json(root / "summary.json", rows)
    write_json(root / "aggregate.json", aggregates)
    print("AGGREGATE", aggregates, flush=True)
