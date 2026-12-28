"""Main four-model DCA² generation; reference trajectories are offline only."""

import gc
import json
import os
import sys
import time
from pathlib import Path
from ..config import digest, read_json, write_json, source_hash
from .options import parse_options


def verify_completed(dest, expected, code_hash):
    """Only reuse completed outputs from the same inputs, code and settings."""
    config = dest / "config.json"
    record = read_json(dest / "complete.json")
    if digest(config) != record.get("config_sha256"):
        raise ValueError(f"Completed configuration changed: {dest}")
    reference = read_json(config)
    if reference.get("code_hash") != code_hash:
        raise ValueError("Source changed: use a new output directory")
    for key, value in expected.items():
        if reference.get(key) != value:
            raise ValueError(
                f"Run settings changed ({key}): use a new output directory"
            )
    media = dest / ("image.png" if reference["backend"] == "flux" else "video.mp4")
    if digest(media) != record.get("media_sha256"):
        raise ValueError(f"Completed media changed: {dest}")


def main():
    args, items = parse_options()
    if args.dry_run:
        print(
            json.dumps({**vars(args), "case_count": len(items)}, indent=2, default=str)
        )
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch

    torch.set_num_threads(8)
    from .stack import Control

    root = args.output.resolve()
    code_hash = source_hash()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".generation.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    ctrl = None
    try:
        load_start = time.perf_counter()
        model = str(Path(args.model_path).resolve())
        if args.backend == "flux":
            from diffusers import FluxPipeline

            pipe = FluxPipeline.from_pretrained(
                model, torch_dtype=torch.bfloat16, local_files_only=True
            ).to("cuda")
            pipe.set_progress_bar_config(disable=True)
            settings = dict(
                width=1024, height=1024, guidance=3.5, max_sequence_length=512
            )

            def invoke(item, steps=20):
                return pipe(
                    item["prompt"],
                    height=1024,
                    width=1024,
                    num_inference_steps=steps,
                    guidance_scale=3.5,
                    max_sequence_length=512,
                    generator=torch.Generator("cpu").manual_seed(item["seed"]),
                    output_type="pt",
                ).images

        elif args.backend == "h3":
            from ..h3.loader import load

            pipe = load(model)
            settings = dict(width=832, height=480, frames=124, fps=24)

            def invoke(item, steps=20):
                return pipe(
                    prompt=item["prompt"],
                    height=480,
                    width=832,
                    num_frames=124,
                    num_inference_steps=steps,
                    generator=torch.Generator("cuda").manual_seed(item["seed"]),
                    output_type="pt",
                    output=["videos", "audio", "sampling_rate"],
                )

        elif args.backend == "hunyuan":
            from ..hunyuan.loader import NativeHunyuan

            native = NativeHunyuan(args.model_path, args.native_repo)
            pipe = native.pipe
            settings = dict(
                width=832,
                height=480,
                frames=81,
                fps=24,
                guidance=1.0,
                embedded_guidance=6.0,
                shift=7.0,
                solver="flow",
                scheduler=native.profile["scheduler"],
            )

            def invoke(item, steps=20):
                return native.generate(item, steps=steps)

        else:
            from ..wan.attention import sdpa

            sys.path.insert(0, str(Path(args.native_repo).resolve()))
            import wan
            import wan.modules.model as wm
            from wan.configs import WAN_CONFIGS

            wm.flash_attention = sdpa
            pipe = wan.WanT2V(WAN_CONFIGS["t2v-1.3B"], model, device_id=0, t5_cpu=False)
            settings = dict(
                width=832,
                height=480,
                frames=81,
                fps=16,
                guidance=5.0,
                shift=5.0,
                solver="unipc",
            )

            def invoke(item, steps=20):
                return pipe.generate(
                    item["prompt"],
                    size=(832, 480),
                    frame_num=81,
                    sampling_steps=steps,
                    shift=5.0,
                    guide_scale=5.0,
                    sample_solver="unipc",
                    seed=item["seed"],
                    offload_model=False,
                )

        load_s = time.perf_counter() - load_start
        print("LOADED", args.backend, load_s, flush=True)
        warm_start = time.perf_counter()
        with torch.inference_mode():
            warm = invoke(items[0], 2)
            del warm
        write_json(
            root / f"runtime_{os.getpid()}_{time.time_ns()}.json",
            dict(
                load_s=load_s,
                warmup_s=time.perf_counter() - warm_start,
                source_sha256=code_hash,
            ),
        )
        ctrl = Control(pipe, args.backend, observation_seed=args.observation_seed)
        for item in items:
            for mode in args.modes:
                dest = root / "cases" / item["id"] / mode
                dest.mkdir(parents=True, exist_ok=True)
                forced = args.forced_full if mode == "stack_dynamic" else None
                if (dest / "complete.json").exists():
                    expected = dict(
                        backend=args.backend,
                        model=model,
                        mode=mode,
                        id=item["id"],
                        prompt=item["prompt"],
                        seed=item["seed"],
                        observation_seed=args.observation_seed,
                        steps=20,
                        **settings,
                    )
                    if mode == "stack_dynamic":
                        expected.update(
                            threshold=args.threshold,
                            strength=args.strength,
                            affine_ridge=args.ridge,
                            calibration_start=args.calibration_start,
                        )
                        if forced is not None:
                            expected["forced_full"] = forced
                    verify_completed(dest, expected, code_hash)
                    print("REUSE_REFERENCE", dest, flush=True)
                    continue
                write_json(dest.parent / "item.json", item)
                ctrl.reset(
                    "dense" if mode == "dense_native" else mode,
                    target=None,
                    threshold=args.threshold,
                    replay=forced,
                    strength=args.strength,
                    ridge=args.ridge,
                    calibration_start=args.calibration_start,
                )
                if mode == "dense_native":
                    ctrl.active = False
                cfg = dict(
                    backend=args.backend,
                    model=model,
                    **item,
                    steps=20,
                    **settings,
                    mode=mode,
                    code_hash=code_hash,
                    gpus=args.gpus,
                    threshold=args.threshold,
                    band=[1, len(ctrl.blocks) - 2],
                    forced_full=sorted(ctrl.forced),
                    calibration_start=args.calibration_start,
                    target=None,
                    observation_tokens=64,
                    current_profile_tokens=0,
                    front_observation_rows=64,
                    full_observation_rows=None,
                    full_statistics=ctrl.correct,
                    strength=args.strength if ctrl.correct else None,
                    affine_ridge=args.ridge if ctrl.correct else None,
                    correction_scope=(
                        "all rows of all native expensive cuts at interior blocks"
                        if ctrl.correct
                        else None
                    ),
                    correction_history=(
                        "actual prior cache; no extra full history copy"
                        if ctrl.correct
                        else None
                    ),
                    application=(
                        "cache writeback after real full block; current output unchanged"
                        if ctrl.correct
                        else None
                    ),
                    observation_seed=args.observation_seed,
                    native_feature_replay=mode == "stack_dynamic",
                    correction="full_cache_calibration" if ctrl.correct else None,
                    dynamic_step_selection=ctrl.dynamic,
                    branch_schedule="conditional branch determines both CFG branches",
                    dynamic_block_selection=False,
                    dtype="native",
                    torch=torch.__version__,
                )
                write_json(dest / "config.json", cfg)
                gc.collect()
                torch.cuda.empty_cache()
                ctrl.sync()
                for d in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(d)
                start = time.perf_counter()
                with torch.inference_mode():
                    result = invoke(item)
                ctrl.sync()
                elapsed = time.perf_counter() - start
                export_start = time.perf_counter()
                assert ctrl.call == (
                    0
                    if mode == "dense_native"
                    else {"h3": 19, "flux": 20, "wan": 40, "hunyuan": 20}[args.backend]
                )
                peak = [
                    torch.cuda.max_memory_allocated(d) / 2**30
                    for d in range(torch.cuda.device_count())
                ]
                if args.backend == "flux":
                    image = result.detach().float().cpu().clamp(0, 1)
                elif args.backend == "h3":
                    image = result["videos"].detach().float().cpu().clamp(0, 1)
                    if args.save_tensors:
                        torch.save(result["audio"].cpu(), dest / "audio.pt")
                elif args.backend == "hunyuan":
                    image = (
                        result["samples"]
                        .detach()
                        .float()
                        .cpu()
                        .clamp(0, 1)
                        .permute(0, 2, 1, 3, 4)
                    )
                else:
                    image = (
                        ((result.detach().float().cpu() + 1) / 2)
                        .clamp(0, 1)
                        .permute(1, 0, 2, 3)[None]
                    )
                assert image.isfinite().all()
                name = "image" if args.backend == "flux" else "video"
                if args.save_tensors:
                    torch.save(image, dest / (name + ".pt"))
                if args.backend == "flux":
                    from PIL import Image

                    Image.fromarray(
                        (image[0].permute(1, 2, 0).numpy() * 255)
                        .round()
                        .astype("uint8")
                    ).save(dest / "image.png")
                else:
                    from diffusers.utils import export_to_video

                    export_to_video(
                        image[0].permute(0, 2, 3, 1).numpy(),
                        str(dest / "video.mp4"),
                        fps=settings["fps"],
                    )
                complete = dict(
                    export_s=time.perf_counter() - export_start,
                    generation_s=elapsed,
                    denoise_s=sum(r["seconds"] for r in ctrl.rows),
                    full_steps=[
                        r["step"] for r in ctrl.rows if r["full"] and r["branch"] == 0
                    ],
                    forward_calls=ctrl.call,
                    computed_blocks=sum(len(r["computed_blocks"]) for r in ctrl.rows),
                    cached_blocks=sum(len(r["cached_blocks"]) for r in ctrl.rows),
                    profile_calls=sum(len(r["profiles"]) for r in ctrl.rows),
                    setup_extra_native_blocks=sum(
                        s.get("extra_evaluations", s["setup"])
                        for r in ctrl.rows
                        for s in r.get("native_shell", [])
                    ),
                    peak_allocated_gib=peak,
                    shape=list(image.shape),
                    finite=True,
                    timing="prompt encoding + native denoising + VAE decode; excludes load/warmup/export/metrics",
                )
                complete.update(
                    calibration_updates=len(ctrl.calibration_events),
                    cached_call_extra_kernels=0,
                    max_fit_workspace_mib=ctrl.max_workspace_bytes / 2**20,
                    max_retained_existing_cache_mib=ctrl.max_retained_old_bytes / 2**20,
                )
                assert complete["profile_calls"] == 0

                complete["media_sha256"] = digest(
                    dest / ("image.png" if args.backend == "flux" else "video.mp4")
                )
                complete["config_sha256"] = digest(dest / "config.json")
                write_json(dest / "calibration_events.json", ctrl.calibration_events)
                write_json(dest / "steps.json", ctrl.rows)
                write_json(dest / "complete.json", complete)
                print("COMPLETE", item["id"], mode, complete, flush=True)
                ctrl.hist = {}
                ctrl.native = {}
                ctrl.front = {}
                del result, image
        ctrl.close()
        ctrl = None
    finally:
        if ctrl is not None:
            ctrl.close()
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
