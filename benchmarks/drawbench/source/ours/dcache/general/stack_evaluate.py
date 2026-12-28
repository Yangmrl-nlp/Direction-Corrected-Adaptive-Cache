"""Full-resolution raw RGB fidelity; optional GPU LPIPS and threaded SSIM."""

import argparse
import concurrent.futures
import math
import os
import statistics
from pathlib import Path
from ..config import read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--gpu", type=int)
    p.add_argument("--ssim-workers", type=int, default=4)
    args = p.parse_args()
    if args.gpu is not None:
        # Evaluation can run on any of the physical GPUs allocated to the
        # H3/Wan sweep, including H3's GPU 2/3 pair.
        assert args.gpu in range(2, 8)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(4)
    device = "cuda" if args.gpu is not None else "cpu"
    net = lpips.LPIPS(net="alex", version="0.1").eval().to(device)
    rows = []

    def frame_stats(pair):
        a, b = pair
        mse = float((a.astype("float64") - b.astype("float64")).__pow__(2).mean())
        ssim = float(
            structural_similarity(
                a,
                b,
                data_range=1.0,
                channel_axis=0,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
        return mse, ssim

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.ssim_workers) as pool:
        for root in map(Path, args.roots):
            for cp in sorted(root.glob("*/*/complete.json")):
                path = cp.parent
                if path.name not in (
                    "stack_dynamic",
                    "stack_replay_gate",
                    "stack_dynamic_gate",
                    "stack_replay_corrected",
                ):
                    continue
                reference = path.parent / "dense"
                cfg, basecfg = (
                    read_json(path / "config.json"),
                    read_json(reference / "config.json"),
                )
                for key in (
                    "model",
                    "prompt",
                    "seed",
                    "steps",
                    "height",
                    "width",
                    "frames",
                    "guidance",
                    "shift",
                    "solver",
                ):
                    assert cfg.get(key) == basecfg.get(key), (path, key)
                if (path / "metrics.json").exists():
                    rows.append(read_json(path / "metrics.json"))
                    continue
                c, b = read_json(cp), read_json(reference / "complete.json")
                name = "image.pt" if cfg["backend"] == "flux" else "video.pt"
                x = torch.load(path / name, weights_only=True)[0].float()
                y = torch.load(reference / name, weights_only=True)[0].float()
                if x.ndim == 3:
                    x = x[None]
                    y = y[None]
                assert x.shape == y.shape and bool(
                    x.isfinite().all() and y.isfinite().all()
                )
                tasks = [
                    pool.submit(frame_stats, (a.numpy(), d.numpy()))
                    for a, d in zip(x, y)
                ]
                distances = []
                with torch.inference_mode():
                    for i in range(0, len(x), 2):
                        distances.extend(
                            net(
                                x[i : i + 2].to(device) * 2 - 1,
                                y[i : i + 2].to(device) * 2 - 1,
                            )
                            .flatten()
                            .cpu()
                            .tolist()
                        )
                stats = [t.result() for t in tasks]
                row = dict(
                    backend=cfg["backend"],
                    case=path.parent.name,
                    mode=path.name,
                    psnr=-10
                    * math.log10(max(statistics.mean(s[0] for s in stats), 1e-30)),
                    ssim=statistics.mean(s[1] for s in stats),
                    lpips=statistics.mean(distances),
                    generation_s=c["generation_s"],
                    base_s=b["generation_s"],
                    denoise_s=c["denoise_s"],
                    base_denoise_s=b["denoise_s"],
                    speedup=b["generation_s"] / c["generation_s"],
                    full_steps=c["full_steps"],
                    computed_blocks=c["computed_blocks"],
                    profile_calls=c["profile_calls"],
                    setup_extra_native_blocks=c["setup_extra_native_blocks"],
                    peak_allocated_gib=c["peak_allocated_gib"],
                    threshold=cfg["threshold"],
                    target=cfg["target"],
                    code_hash=cfg["code_hash"],
                    frames=len(x),
                    reference=str(reference / name),
                    lpips_device=device,
                    ssim_definition="skimage Gaussian sigma1.5 population covariance",
                    psnr_definition="overall per-video RGB MSE, then case-macro mean",
                )
                write_json(path / "metrics.json", row)
                rows.append(row)
                print("METRIC", row, flush=True)
                del x, y, tasks
    aggregate = []
    for backend, mode in sorted({(r["backend"], r["mode"]) for r in rows}):
        rr = [r for r in rows if (r["backend"], r["mode"]) == (backend, mode)]
        assert len(rr) == len({r["case"] for r in rr}), "Duplicate cases across roots"
        aggregate.append(
            dict(
                backend=backend,
                mode=mode,
                n=len(rr),
                speedup=sum(r["base_s"] for r in rr)
                / sum(r["generation_s"] for r in rr),
                denoise_speedup=sum(r["base_denoise_s"] for r in rr)
                / sum(r["denoise_s"] for r in rr),
                mean_full_steps=statistics.mean(len(r["full_steps"]) for r in rr),
                mean_generation_s=statistics.mean(r["generation_s"] for r in rr),
                mean_dense_s=statistics.mean(r["base_s"] for r in rr),
                **{
                    k: statistics.mean(r[k] for r in rr)
                    for k in (
                        "psnr",
                        "ssim",
                        "lpips",
                        "computed_blocks",
                        "profile_calls",
                    )
                },
            )
        )
    out = Path(args.output)
    write_json(out / "summary.json", rows)
    write_json(out / "aggregate.json", aggregate)
    print("AGGREGATE", aggregate, flush=True)


if __name__ == "__main__":
    main()
