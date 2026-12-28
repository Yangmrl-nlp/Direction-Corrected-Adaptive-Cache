"""Generation and resumable experiment runner."""

import importlib.metadata
import os
import time
from pathlib import Path
from .config import (
    fingerprint,
    load_inputs,
    read_json,
    source_hash,
    write_json,
    validate_preset,
)


def generate(args):
    import torch
    from diffusers.utils import export_to_video
    from .h3.loader import load
    from .h3.controller import Control

    if args.steps != 20:
        raise ValueError(
            "The bundled H3 presets are validated only for 20 steps / 19 native calls"
        )
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two GPUs using --gpus")
    items, configs = load_inputs(args.manifest, args.presets, args.cases, args.modes)
    threshold = getattr(args, "cache_threshold", None)
    if threshold is not None:
        dynamic = [
            k for k, c in configs.items() if c.get("front_threshold") is not None
        ]
        if not dynamic:
            raise ValueError("--cache-threshold requires a dynamic_front preset")
        for key in dynamic:
            configs[key] = dict(configs[key], front_threshold=threshold)
            validate_preset(configs[key])
    output = Path(args.output).resolve()
    model_path = str(Path(args.model).resolve())
    torch.set_num_threads(args.cpu_threads)
    torch.cuda.set_device(0)
    code_hash = source_hash()
    environment = {
        k: importlib.metadata.version(k)
        for k in ["torch", "diffusers", "transformers", "accelerate"]
    }
    lock = output / ".generation.lock"
    output.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"{lock} exists; check its PID before removing a stale lock. Use separate outputs for parallel jobs."
        ) from exc
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    try:
        _generate(
            args,
            items,
            configs,
            output,
            model_path,
            code_hash,
            environment,
            torch,
            load,
            Control,
            export_to_video,
        )
    finally:
        lock.unlink(missing_ok=True)
        import gc

        gc.collect()
        torch.cuda.empty_cache()


def _generate(
    args,
    items,
    configs,
    output,
    model_path,
    code_hash,
    environment,
    torch,
    load,
    Control,
    export_to_video,
):
    def sync():
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

    jobs = []
    for item in items:
        for mode, cfg in configs.items():
            config = dict(
                item,
                mode=mode,
                model=model_path,
                gpus=args.gpus,
                height=args.height,
                width=args.width,
                frames=args.frames,
                steps=args.steps,
                fps=24,
                cache=cfg,
                source_hash=code_hash,
                environment=environment,
                prefix_replayed=0,
                profile_budget=64,
                cache_storage="cuda:1; raw FP32 or A/M BF16",
                timed_from_noise_through_decode=True,
                model_load_and_export_excluded=True,
            )
            config["fingerprint"] = fingerprint(config)
            run = output / item["id"] / mode
            if (run / "complete.json").exists():
                if (
                    read_json(run / "config.json").get("fingerprint")
                    != config["fingerprint"]
                ):
                    raise ValueError(
                        f"Completed output has a different configuration/code: {run}; use a new --output"
                    )
                print("SKIP_COMPLETE", item["id"], mode, flush=True)
            else:
                jobs.append((item, mode, cfg, config, run))
    if not jobs:
        return
    pipe = load(model_path)
    ctrl = Control(pipe)
    kwargs = dict(
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        output_type="pt",
        output=["videos", "audio", "sampling_rate"],
    )
    with torch.inference_mode():
        item = jobs[0][0]
        warm = pipe(
            prompt=item["prompt"],
            **kwargs,
            num_inference_steps=2,
            generator=torch.Generator(device="cuda").manual_seed(item["seed"]),
        )
        sync()
        del warm
        torch.cuda.empty_cache()
        for item, mode, cfg, config, run in jobs:
            run.mkdir(parents=True, exist_ok=True)
            write_json(run / "config.json", config)
            runtime_cfg = dict(cfg)
            if cfg.get("structure_probe"):
                runtime_cfg["structure_output"] = str(run / "structure")
            ctrl.begin(mode, item["id"], runtime_cfg)
            sync()
            for device in [0, 1]:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            result = pipe(
                prompt=item["prompt"],
                **kwargs,
                num_inference_steps=args.steps,
                generator=torch.Generator(device="cuda").manual_seed(item["seed"]),
            )
            sync()
            end = time.perf_counter()
            assert ctrl.i == 19
            runtime = dict(
                generation_s=end - start,
                denoise_span_s=ctrl.last - ctrl.first,
                forward_s=sum(r["seconds"] for r in ctrl.rows),
                before_first_forward_s=ctrl.first - start,
                after_last_forward_s=end - ctrl.last,
                peak_allocated_gb=[
                    torch.cuda.max_memory_allocated(i) / 1e9 for i in [0, 1]
                ],
            )
            ctrl.finish()
            video = result["videos"].cpu()
            audio = result["audio"].cpu()
            assert video.isfinite().all() and audio.isfinite().all()
            torch.save(video, run / "video.pt")
            torch.save(audio, run / "audio.pt")
            torch.save(ctrl.traces, run / "trace.pt")
            write_json(run / "observations.json", ctrl.rows)
            write_json(run / "diagnostics.json", ctrl.diag)
            export_to_video(
                video[0].permute(0, 2, 3, 1).float().numpy(),
                str(run / "video.mp4"),
                fps=24,
            )
            counts = dict(
                finite=True,
                calls=19,
                full_steps=sum(r["full"] for r in ctrl.rows),
                computed_block_calls=sum(len(r["computed_blocks"]) for r in ctrl.rows),
                cached_block_calls=sum(len(r["cached_blocks"]) for r in ctrl.rows),
                profile_calls=sum(len(r["profiles"]) for r in ctrl.rows),
                **runtime,
            )
            if cfg.get("structure_probe"):
                counts.update(
                    offline_structure_probe=True,
                    speed_comparison_valid=False,
                    extra_native_block_calls=sum(
                        r.get("structure_probe", {}).get("native_extra_block_calls", 0)
                        for r in ctrl.rows
                    ),
                )
            assert counts["computed_block_calls"] + counts["cached_block_calls"] == 950
            write_json(run / "complete.json", counts)
            print("COMPLETE", item["id"], mode, counts, flush=True)
            ctrl.hist = {}
            ctrl.traces = []
            del result, video, audio
            torch.cuda.empty_cache()
