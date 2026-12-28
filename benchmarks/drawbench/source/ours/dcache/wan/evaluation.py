"""Dense-referenced metrics; use uncompressed tensors, never comparison MP4s."""

import csv
import math
import statistics
from pathlib import Path
from ..config import read_json, write_json
from .experiment import inputs


def evaluate(args):
    import numpy as np
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(args.metric_threads)
    items, configs = inputs(args)
    root = Path(args.output).resolve()
    net = lpips.LPIPS(net="alex", version="0.1").eval()
    rows = []
    for item in items:
        ref = root / item["id"] / "dense"
        base = read_json(ref / "complete.json")
        base_cfg = read_json(ref / "config.json")
        dense = torch.load(ref / "video.pt", weights_only=True)[0].float().clamp(0, 1)
        for mode in configs:
            if mode == "dense":
                continue
            p = root / item["id"] / mode
            complete = read_json(p / "complete.json")
            cfg = read_json(p / "config.json")
            for key in [
                "prompt",
                "seed",
                "model",
                "steps",
                "height",
                "width",
                "frames",
                "fps",
                "solver",
                "shift",
                "guidance",
            ]:
                if cfg[key] != base_cfg[key]:
                    raise ValueError(f"Dense/candidate mismatch: {p}: {key}")
            video = torch.load(p / "video.pt", weights_only=True)[0].float().clamp(0, 1)
            assert video.shape == dense.shape and video.isfinite().all()
            ms = (video.double() - dense.double()).square().mean((1, 2, 3))
            lv, ss = [], []
            with torch.inference_mode():
                for i in range(0, len(video), 2):
                    lv += (
                        net(2 * video[i : i + 2] - 1, 2 * dense[i : i + 2] - 1)
                        .flatten()
                        .tolist()
                    )
            for x, y in zip(video, dense):
                ss.append(
                    float(
                        structural_similarity(
                            x.permute(1, 2, 0).numpy(),
                            y.permute(1, 2, 0).numpy(),
                            data_range=1.0,
                            channel_axis=-1,
                            gaussian_weights=True,
                            sigma=1.5,
                            use_sample_covariance=False,
                        )
                    )
                )
            d, db = video[1:] - video[:-1], dense[1:] - dense[:-1]
            q = dict(
                psnr=-10 * math.log10(max(float(ms.mean()), 1e-30)),
                frame_mean_psnr=float((-10 * torch.log10(ms.clamp_min(1e-30))).mean()),
                ssim=float(np.mean(ss)),
                lpips=float(np.mean(lv)),
                rgb_mse=float(ms.mean()),
                temporal_delta_rmse=float((d - db).square().mean().sqrt()),
                motion_energy_ratio=float(
                    d.square().mean() / db.square().mean().clamp_min(1e-12)
                ),
                frames=len(video),
                reference=str(ref / "video.pt"),
            )
            with (p / "frame_metrics.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["frame", "lpips", "ssim", "mse"])
                w.writerows(zip(range(len(video)), lv, ss, ms.tolist()))
            write_json(p / "metrics.json", q)
            rows.append(
                dict(
                    case=item["id"],
                    mode=mode,
                    base_s=base["generation_s"],
                    generation_s=complete["generation_s"],
                    speedup=base["generation_s"] / complete["generation_s"],
                    **{k: q[k] for k in ["psnr", "ssim", "lpips"]},
                )
            )
            print("METRICS", item["id"], mode, q, flush=True)
            del video, d, db
    aggregates = []
    for mode in configs:
        a = [r for r in rows if r["mode"] == mode]
        if a:
            aggregates.append(
                dict(
                    mode=mode,
                    n=len(a),
                    speedup=sum(r["base_s"] for r in a)
                    / sum(r["generation_s"] for r in a),
                    **{
                        k: statistics.mean(r[k] for r in a)
                        for k in ["psnr", "ssim", "lpips"]
                    },
                )
            )
    write_json(root / "summary.json", rows)
    write_json(root / "aggregate.json", aggregates)
    for name, data in [("summary", rows), ("aggregate", aggregates)]:
        if data:
            with (root / (name + ".csv")).open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print("AGGREGATE", aggregates, flush=True)
