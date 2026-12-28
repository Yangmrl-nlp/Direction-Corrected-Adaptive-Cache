"""Dense-referenced metrics; use uncompressed tensors, never comparison MP4s."""

import csv
import math
import statistics
from pathlib import Path
from .config import load_inputs, read_json, write_json


def evaluate(args):
    import numpy as np
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(args.metric_threads)
    items, configs = load_inputs(args.manifest, args.presets, args.cases, args.modes)
    root = Path(args.output).resolve()
    net = lpips.LPIPS(net="alex", version="0.1").eval()
    rows = []
    for item in items:
        ref = root / item["id"] / "dense"
        base = read_json(ref / "complete.json")
        base_cfg = read_json(ref / "config.json")
        dense = torch.load(ref / "video.pt", weights_only=True)[0].float().clamp(0, 1)
        dense_trace = torch.load(ref / "trace.pt", weights_only=True)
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
            trace = torch.load(p / "trace.pt", weights_only=True)
            assert len(trace) == len(dense_trace) == 19
            drift = []
            for t, dt in zip(trace, dense_trace):
                assert t["step"] == dt["step"]
                drift.append(
                    dict(
                        step=t["step"],
                        **{
                            k + "_mse": float(
                                (t[k].double() - dt[k].double()).square().mean()
                            )
                            for k in ["x", "v", "xa", "va"]
                        },
                    )
                )
            assert all(
                x[k] == 0
                for x in drift[:2]
                for k in ["x_mse", "v_mse", "xa_mse", "va_mse"]
            )
            q["warmup_dense_exact"] = True
            with (p / "frame_metrics.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["frame", "lpips", "ssim", "mse"])
                w.writerows(zip(range(len(video)), lv, ss, ms.tolist()))
            write_json(p / "metrics.json", q)
            write_json(p / "drift.json", drift)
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


def verify(args):
    """Bitwise migration check against existing runs, with metadata checks."""
    import torch

    torch.set_num_threads(args.metric_threads)
    items, configs = load_inputs(args.manifest, args.presets, args.cases, args.modes)
    reports = []
    for item in items:
        for mode in configs:
            p = Path(args.output) / item["id"] / mode
            ref = Path(args.reference_root) / item["id"] / mode
            new_cfg, old_cfg = (
                read_json(p / "config.json"),
                read_json(ref / "config.json"),
            )
            for key in [
                "prompt",
                "seed",
                "steps",
                "height",
                "width",
                "frames",
                "cache",
            ]:
                assert new_cfg[key] == old_cfg[key], (item["id"], mode, key)
            for filename in ["video.pt", "audio.pt"]:
                x = torch.load(p / filename, weights_only=True)
                y = torch.load(ref / filename, weights_only=True)
                assert torch.equal(x, y), (item["id"], mode, filename)
                del x, y
            x = torch.load(p / "trace.pt", weights_only=True)
            y = torch.load(ref / "trace.pt", weights_only=True)
            assert len(x) == len(y) == 19
            for a, b in zip(x, y):
                assert a["step"] == b["step"]
                for key in ["x", "v", "xa", "va"]:
                    assert torch.equal(a[key], b[key]), (mode, a["step"], key)
            reports.append(
                dict(case=item["id"], mode=mode, video_audio_trace_bitwise_equal=True)
            )
    write_json(Path(args.output) / "migration_verification.json", reports)
    print("VERIFIED", reports, flush=True)
