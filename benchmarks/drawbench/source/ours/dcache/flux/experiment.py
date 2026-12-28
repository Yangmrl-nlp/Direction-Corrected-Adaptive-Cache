"""Native BF16 FLUX 20-step paired experiments; no serving/compilation framework."""

import os
from pathlib import Path
import time
from ..config import write_json, read_json, fingerprint, source_hash


def generate(args):
    import torch
    from diffusers import FluxPipeline
    from .controller import Control

    assert args.steps == 20 and args.width % 16 == 0 and args.height % 16 == 0
    assert len(args.gpus.split(",")) == 1
    torch.set_num_threads(args.cpu_threads)
    items = read_json(args.manifest)
    if args.cases != "all":
        selected = args.cases.split(",")
        assert set(selected) <= {x["id"] for x in items}
        items = [x for x in items if x["id"] in selected]
    modes = args.modes.split(",")
    assert len(modes) == len(set(modes))
    allowed = {
        "dense",
        "audit",
        "fixed_gate",
        "fixed_fix",
        "fixed_diagnostic",
        "dynamic033",
        "dynamic050",
        "dynamic075",
        "dynamic100",
        "dynamic",
        "replay_gate",
    }
    assert all(
        m in allowed or (m.startswith("dynamic") and m[7:].isdigit() and int(m[7:]) > 0)
        for m in modes
    )
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".generation.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    ctrl = None
    try:
        load_start = time.perf_counter()
        pipe = FluxPipeline.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        print("MODEL_LOADED", time.perf_counter() - load_start, flush=True)
        # Every runner warms up all native operations before collecting latency.
        with torch.inference_mode():
            pipe(
                "A red apple on a table.",
                height=args.height,
                width=args.width,
                num_inference_steps=2,
                guidance_scale=args.guidance,
                generator=torch.Generator("cpu").manual_seed(1729),
                output_type="pt",
            )
        torch.cuda.synchronize()
        ctrl = Control(pipe)
        for item in items:
            assert Path(item["id"]).name == item["id"]
            for mode in modes:
                p = root / item["id"] / mode
                assert not (p / "complete.json").exists(), (
                    f"Preserve completed results; use a new root: {p}"
                )
                threshold = (
                    args.cache_threshold
                    if mode == "dynamic"
                    else int(mode[7:]) / 100
                    if mode.startswith("dynamic")
                    else None
                )
                assert mode != "dynamic" or threshold is not None
                diagnostic = mode == "fixed_diagnostic"
                forced = None
                if mode == "replay_gate":
                    reference = (
                        root / item["id"] / getattr(args, "flux_replay", "dynamic050")
                    )
                    forced = read_json(reference / "complete.json")["full_steps"]
                target = (
                    args.flux_target
                    if args.flux_target is not None
                    else round(20 / 49 * (len(ctrl.blocks) - 1))
                )
                cfg = dict(
                    backend="flux",
                    model=args.model,
                    prompt=item["prompt"],
                    seed=item["seed"],
                    steps=args.steps,
                    width=args.width,
                    height=args.height,
                    guidance=args.guidance,
                    mode=mode,
                    threshold=threshold,
                    band=[1, len(ctrl.blocks) - 2],
                    target=target,
                    profile_tokens=64,
                    correction="none"
                    if mode in ("fixed_gate", "replay_gate")
                    else "H3 nonnegative affine + bounded six-state residual",
                    dtype="bfloat16",
                    cache_storage="same GPU",
                    gpus=args.gpus,
                    max_sequence_length=512,
                    code_hash=source_hash(),
                    diagnostic=diagnostic,
                    manifest_source=item.get("source"),
                    caption_id=item.get("caption_id"),
                    replay_source=args.flux_replay if mode == "replay_gate" else None,
                    torch=torch.__version__,
                    timing="prompt encoding + denoising + VAE decode; excludes model load/warmup/export/metrics",
                )
                cfg["fingerprint"] = fingerprint(cfg)
                p.mkdir(parents=True, exist_ok=True)
                write_json(p / "config.json", cfg)
                ctrl.reset(
                    mode,
                    args.steps,
                    threshold,
                    correction=mode not in ("fixed_gate", "replay_gate"),
                    diagnostics=diagnostic,
                    forced=forced,
                    target=target,
                )
                latent = {}

                def callback(pipeline, step, timestep, kw):
                    if step == args.steps - 1:
                        latent["final"] = kw["latents"].detach().clone()
                    return kw

                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                print("START", item["id"], mode, flush=True)
                with torch.inference_mode():
                    image = pipe(
                        item["prompt"],
                        height=args.height,
                        width=args.width,
                        num_inference_steps=args.steps,
                        guidance_scale=args.guidance,
                        max_sequence_length=512,
                        generator=torch.Generator("cpu").manual_seed(item["seed"]),
                        output_type="pt",
                        callback_on_step_end=callback,
                        callback_on_step_end_tensor_inputs=["latents"],
                    ).images
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert ctrl.step == args.steps and image.isfinite().all()
                result = image.detach().float().cpu().clamp(0, 1)
                torch.save(result, p / "image.pt")
                torch.save(latent["final"].cpu(), p / "latent.pt")
                from PIL import Image

                Image.fromarray(
                    (result[0].permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                ).save(p / "image.png")
                write_json(p / "steps.json", ctrl.rows)
                if ctrl.audit:
                    write_json(p / "implementation_audit.json", ctrl.audit)
                if mode == "audit":
                    dense = torch.load(
                        root / item["id"] / "dense" / "latent.pt", weights_only=True
                    )
                    assert torch.equal(dense, latent["final"].cpu()), (
                        "Instrumented full path changed native latent"
                    )
                    write_json(
                        p / "full_path_audit.json", {"latent_bitwise_equal": True}
                    )
                complete = dict(
                    generation_s=elapsed,
                    denoise_s=sum(r["seconds"] for r in ctrl.rows),
                    forward_calls=ctrl.step,
                    full_steps=[r["step"] for r in ctrl.rows if r["full"]],
                    full_block_evaluations=sum(
                        len(r["computed_blocks"]) for r in ctrl.rows
                    ),
                    profile_calls=sum(len(r["profiles"]) for r in ctrl.rows),
                    peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30,
                    diagnostic=diagnostic or mode == "audit",
                    shape=list(result.shape),
                    finite=True,
                )
                write_json(p / "complete.json", complete)
                print("COMPLETE", item["id"], mode, complete, flush=True)
                latent.clear()
                del image, result
        ctrl.close()
        ctrl = None
    finally:
        if ctrl is not None:
            ctrl.close()
        lock.unlink(missing_ok=True)
