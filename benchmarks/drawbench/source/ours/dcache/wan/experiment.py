"""Native Wan 1.3B pilot with causal caches and matching dense-reference outputs."""

import gc
import hashlib
import os
from pathlib import Path
import sys
import time
from ..config import ROOT, read_json, write_json, fingerprint, source_hash


def inputs(args):
    items = read_json(args.manifest)
    names = [x["id"] for x in items]
    assert len(names) == len(set(names))
    for n in names:
        assert Path(n).name == n and n not in (".", "..")
    selected = names if args.cases == "all" else args.cases.split(",")
    assert set(selected) <= set(names)
    modes = args.modes.split(",")
    assert set(modes) <= {
        "dense",
        "front10_gate",
        "front10_fix",
        "spread7_gate",
        "spread7_fix",
        "spread9_gate",
        "front10_mean",
        "front10_signed",
        "front10_state",
        "front10_mean4",
        "front10_signed4",
        "front10_state4",
        "dynamic_risk3",
        "dynamic_risk6",
        "dynamic_coherent6",
        "dynamic_coherent_q6",
    }
    assert len(modes) == len(set(modes))
    return [x for x in items if x["id"] in selected], modes


def generate(args):
    import torch
    import imageio.v2 as imageio
    from .controller import Control, sdpa, profile

    assert (
        args.steps == 20
        and args.frames % 4 == 1
        and args.width % 16 == 0
        and args.height % 16 == 0
    )
    assert len(args.gpus.split(",")) == 1, "Wan pilot uses one GPU per runner"
    torch.set_num_threads(args.cpu_threads)
    sys.path.insert(0, str(ROOT / "third_party/Wan2.1"))
    import wan
    import wan.modules.model as wm

    wm.flash_attention = sdpa
    from wan.configs import WAN_CONFIGS

    items, modes = inputs(args)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    vendor_hash = fingerprint(
        {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "third_party/Wan2.1").rglob("*.py"))
        }
    )
    configs = {}
    for item in items:
        for mode in modes:
            full = (
                list(range(20))
                if mode == "dense"
                else [0, 1, 2, 5, 9, 14, 19]
                if mode.startswith("spread7")
                else [0, 1, 2, 4, 7, 10, 13, 16, 19]
                if mode.startswith("spread9")
                else [0, 1, 2, 3, 4, 19]
                if mode.startswith("dynamic_")
                else [0, 1, 2, 3, 4, 10, 19]
            )
            cfg = {
                "backend": "wan",
                "model": args.model,
                "prompt": item["prompt"],
                "seed": item["seed"],
                "steps": args.steps,
                "width": args.width,
                "height": args.height,
                "frames": args.frames,
                "fps": args.fps,
                "solver": args.solver,
                "shift": args.shift,
                "guidance": args.guidance,
                "mode": mode,
                "full": full,
                "band": [1, 28],
                "profile_block": 12
                if mode.endswith(("_fix", "_mean", "_signed", "_state"))
                else None,
                "profile_blocks": [6, 12, 18, 24]
                if mode in ("front10_mean4", "front10_signed4", "front10_state4")
                else [12]
                if mode.endswith(("_fix", "_mean", "_signed", "_state"))
                else [],
                "correction": mode.rsplit("_", 1)[-1],
                "state_rank": 8
                if mode in ("front10_state", "front10_state4")
                else None,
                "gpus": args.gpus,
                "code_hash": source_hash(),
                "vendor_hash": vendor_hash,
                "torch": torch.__version__,
                "attention": "native dense SDPA",
                "offload_model": False,
            }
            cfg["risk_scheduler"] = (
                {
                    "threshold": float(mode[-1]),
                    "coherent_anchors": mode.startswith("dynamic_coherent"),
                    "global_quantile": 0.75
                    if mode.startswith("dynamic_coherent_q")
                    else 0.5,
                }
                if mode.startswith("dynamic_")
                else None
            )
            if cfg["risk_scheduler"]:
                cfg.update(
                    profile_block=12,
                    profile_blocks=[12],
                    correction="nonnegative_affine",
                    dynamic_schedule=True,
                )
            cfg["fingerprint"] = fingerprint(cfg)
            p = root / item["id"] / mode
            if (p / "complete.json").exists():
                assert (
                    read_json(p / "config.json")["fingerprint"] == cfg["fingerprint"]
                ), f"Use new output directory: {p}"
                print("SKIP_COMPLETE", item["id"], mode, flush=True)
            else:
                configs[(item["id"], mode)] = (p, cfg)
    if not configs:
        return
    lock = root / ".generation.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    ctrl = None
    try:
        start = time.perf_counter()
        pipe = wan.WanT2V(
            WAN_CONFIGS["t2v-1.3B"], args.model, device_id=0, t5_cpu=False
        )
        print("MODEL_LOADED", time.perf_counter() - start, flush=True)
        # Native all-FP32 parameter storage, normal BF16 autocast; no conversion.
        gen = torch.Generator(device="cuda").manual_seed(1729)
        ax = [torch.randn(16, 1, 8, 8, device="cuda", generator=gen)]
        ac = [torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16, generator=gen)]
        at = torch.tensor([700.0], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = pipe.model(ax, t=at, context=ac, seq_len=16)[0]
            ctrl = Control(pipe.model)
            ctrl.reset("front10_gate")
            hooked = pipe.model(ax, t=at, context=ac, seq_len=16)[0]
            assert torch.equal(ref, hooked), "Native full-path audit failed"
        audit = {
            "full_path_bitwise_equal": True,
            "scope": "synthetic 16-token native forward",
        }
        captured = {}

        def capture(b, a, k):
            captured.update({"x": a[0], **k})

        h = pipe.model.blocks[12].register_forward_pre_hook(capture, with_kwargs=True)
        ctrl.reset("dense")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pipe.model(ax, t=at, context=ac, seq_len=16)
            h.remove()
            b = pipe.model.blocks[12]
            truth = ctrl.originals[12](**captured)
            g = (b.modulation + captured["e"]).chunk(6, dim=1)
            idx = torch.tensor([0, 3, 7, 12], device="cuda")
            approx = profile(
                b,
                captured["x"],
                g,
                captured["seq_lens"],
                captured["grid_sizes"],
                captured["freqs"],
                captured["context"],
                captured["context_lens"],
                idx,
            )
            rel = float((approx - truth[:, idx]).norm() / truth[:, idx].norm())
            audit["sparse_profile_relative_l2"] = rel
            assert rel < 0.01, audit
        write_json(root / "implementation_audit.json", audit)
        print("AUDIT", audit, flush=True)
        captured.clear()
        del ax, ac, at, ref, hooked, truth, approx
        for item in items:
            for mode in modes:
                if (item["id"], mode) not in configs:
                    continue
                p, cfg = configs[(item["id"], mode)]
                p.mkdir(parents=True, exist_ok=True)
                write_json(p / "config.json", cfg)
                ctrl.reset(
                    mode
                    if mode
                    in (
                        "dense",
                        "front10_mean",
                        "front10_signed",
                        "front10_state",
                        "front10_mean4",
                        "front10_signed4",
                        "front10_state4",
                    )
                    else "front10_fix"
                    if mode.endswith("_fix") or mode.startswith("dynamic_")
                    else "front10_gate",
                    cfg["full"],
                    scheduler_threshold=cfg["risk_scheduler"]["threshold"]
                    if cfg["risk_scheduler"]
                    else None,
                    coherent_anchors=cfg["risk_scheduler"].get(
                        "coherent_anchors", False
                    )
                    if cfg["risk_scheduler"]
                    else False,
                    global_quantile=cfg["risk_scheduler"].get("global_quantile", 0.5)
                    if cfg["risk_scheduler"]
                    else 0.5,
                )
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                print("START", item["id"], mode, flush=True)
                video = pipe.generate(
                    item["prompt"],
                    size=(args.width, args.height),
                    frame_num=args.frames,
                    sampling_steps=args.steps,
                    shift=args.shift,
                    guide_scale=args.guidance,
                    sample_solver=args.solver,
                    seed=item["seed"],
                    offload_model=False,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert ctrl.call == 40 and video.isfinite().all()
                v = (
                    ((video.detach().float().cpu() + 1) / 2)
                    .clamp(0, 1)
                    .permute(1, 0, 2, 3)[None]
                )
                torch.save(v, p / "video.pt")
                imageio.mimwrite(
                    p / "video.mp4",
                    (v[0].permute(0, 2, 3, 1).numpy() * 255).round().astype("uint8"),
                    fps=args.fps,
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                )
                write_json(p / "observations.json", ctrl.records)
                write_json(p / "timesteps.json", ctrl.timesteps)
                if ctrl.scheduler is not None:
                    write_json(p / "schedule.json", ctrl.scheduler.decisions)
                actual_full = (
                    [r["step"] for r in ctrl.scheduler.decisions if r["full"]]
                    if ctrl.scheduler is not None
                    else cfg["full"]
                )
                actual_blocks = (
                    2 * sum(len(r["computed_blocks"]) for r in ctrl.scheduler.decisions)
                    if ctrl.scheduler is not None
                    else 2 * (len(cfg["full"]) * 30 + (20 - len(cfg["full"])) * 2)
                )
                write_json(
                    p / "complete.json",
                    {
                        "generation_s": elapsed,
                        "forward_calls": ctrl.call,
                        "full_steps": actual_full,
                        "full_block_evaluations": actual_blocks,
                        "profile_calls": len(ctrl.records),
                        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
                        "timing": "prompt encoding + denoising + VAE decode; excludes load/warmup/export/metrics",
                        "shape": list(v.shape),
                        "finite": True,
                    },
                )
                print("COMPLETE", item["id"], mode, elapsed, flush=True)
                del video, v
        ctrl.close()
        ctrl = None
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        if ctrl is not None:
            ctrl.close()
        lock.unlink(missing_ok=True)
