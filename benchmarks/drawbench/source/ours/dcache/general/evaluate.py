"""Uncompressed, full-resolution paired fidelity and case-macro aggregation."""

import argparse
import math
import statistics
from pathlib import Path
from ..config import read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    args = p.parse_args()
    import torch
    import lpips
    from skimage.metrics import structural_similarity

    torch.set_num_threads(4)
    net = lpips.LPIPS(net="alex", version="0.1").eval()
    root = Path(args.root)
    rows = []
    for complete_path in sorted(root.glob("*/*/complete.json")):
        path = complete_path.parent
        if path.name in ("dense", "audit"):
            continue
        reference = path.parent / "dense"
        cfg, refcfg = (
            read_json(path / "config.json"),
            read_json(reference / "config.json"),
        )
        for key in [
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
        ]:
            assert cfg.get(key) == refcfg.get(key), (path, key)
        c, b = read_json(complete_path), read_json(reference / "complete.json")
        if (path / "metrics.json").exists():
            rows.append(read_json(path / "metrics.json"))
            continue
        audit = path / "migration_audit.json"
        manual = path.parent / "fixed_gate" / "metrics.json"
        if path.name.startswith("native_gate") and audit.exists() and manual.exists():
            proof = read_json(audit)
            if proof["bitwise_equal"]:
                q = read_json(manual)
                row = dict(
                    q,
                    mode=path.name,
                    generation_s=c["generation_s"],
                    base_s=b["generation_s"],
                    speedup=b["generation_s"] / c["generation_s"],
                    base_denoise_s=b["denoise_s"],
                    denoise_s=c["denoise_s"],
                    denoise_speedup=b["denoise_s"] / c["denoise_s"],
                    full_steps=c["full_steps"],
                    computed_blocks=c["computed_blocks"],
                    peak_allocated_gib=c["peak_allocated_gib"],
                    fidelity_reused_from_bitwise_equivalent=str(manual),
                    equivalence_audit=str(audit),
                )
                write_json(path / "metrics.json", row)
                rows.append(row)
                print("EXACT_METRIC_REUSE", row, flush=True)
                continue
        name = "image.pt" if cfg["backend"] == "flux" else "video.pt"
        x = torch.load(path / name, weights_only=True)[0].float()
        y = torch.load(reference / name, weights_only=True)[0].float()
        if x.ndim == 3:
            x = x[None]
            y = y[None]
        assert x.shape == y.shape and x.isfinite().all()
        losses = []
        ss = []
        ms = []
        with torch.inference_mode():
            for a, d in zip(x, y):
                ms.append(float((a.double() - d.double()).square().mean()))
                losses.append(float(net(a[None] * 2 - 1, d[None] * 2 - 1)))
                ss.append(
                    float(
                        structural_similarity(
                            a.permute(1, 2, 0).numpy(),
                            d.permute(1, 2, 0).numpy(),
                            data_range=1.0,
                            channel_axis=-1,
                            gaussian_weights=True,
                            sigma=1.5,
                            use_sample_covariance=False,
                        )
                    )
                )
        row = dict(
            case=path.parent.name,
            mode=path.name,
            backend=cfg["backend"],
            psnr=-10 * math.log10(max(statistics.mean(ms), 1e-30)),
            ssim=statistics.mean(ss),
            lpips=statistics.mean(losses),
            base_s=b["generation_s"],
            generation_s=c["generation_s"],
            speedup=b["generation_s"] / c["generation_s"],
            base_denoise_s=b["denoise_s"],
            denoise_s=c["denoise_s"],
            denoise_speedup=b["denoise_s"] / c["denoise_s"],
            full_steps=c["full_steps"],
            computed_blocks=c["computed_blocks"],
            peak_allocated_gib=c["peak_allocated_gib"],
            frames=len(x),
            reference=str(reference / name),
        )
        write_json(path / "metrics.json", row)
        rows.append(row)
        print("METRIC", row, flush=True)
        del x, y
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


if __name__ == "__main__":
    main()
