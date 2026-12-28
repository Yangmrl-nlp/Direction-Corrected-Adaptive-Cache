#!/usr/bin/env python3
import argparse
import json
import time
import math
import sys
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "drawbench" / "source"
sys.path.insert(0, str(SOURCE / "ours"))


def load_manifest(path):
    return json.loads(Path(path).read_text())


def resize_image(image, target_area=512 * 512):
    from PIL import Image

    w, h = image.size
    scale = math.sqrt(target_area / float(w * h))
    nw = max(64, int(round(w * scale / 16) * 16))
    nh = max(64, int(round(h * scale / 16) * 16))
    return image.resize((nw, nh), Image.Resampling.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--method", required=True, choices=["dense", "dca2_slow", "dca2_fast"]
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--phase", choices=["validate", "generate"], default="generate")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    import torch
    from PIL import Image
    from diffusers import QwenImageEditPipeline
    from dcache.general.stack import Control

    manifest = load_manifest(args.manifest)
    global_indices = {item["key"]: index for index, item in enumerate(manifest)}
    if args.phase == "validate":
        manifest = [manifest[0], manifest[83]]
    pipe = QwenImageEditPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    control = Control(pipe, "qwen") if args.method != "dense" else None
    root = Path(args.output) / args.method
    for n, item in enumerate(manifest):
        global_index = global_indices[item["key"]]
        seed = args.seed + global_index
        lang = item["instruction_language"]
        task = item["task_type"]
        key = item["key"]
        dest = root / "fullset" / task / lang / f"{key}.png"
        meta = (
            Path(args.output) / "validation" / args.method / f"{key}.json"
            if args.phase == "validate"
            else dest.with_suffix(".json")
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        meta.parent.mkdir(parents=True, exist_ok=True)
        if args.phase == "generate" and dest.exists() and meta.exists():
            continue
        image = Image.open(item["image_path"]).convert("RGB")
        image = resize_image(image)

        def invoke():
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(
                    image=image,
                    prompt=item["instruction"],
                    true_cfg_scale=4.0,
                    negative_prompt=" ",
                    num_inference_steps=args.steps,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    output_type="pil",
                )
            torch.cuda.synchronize()
            return result.images[0], time.perf_counter() - start

        torch.cuda.reset_peak_memory_stats()
        if control:
            threshold = 0.1 if args.method == "dca2_slow" else 0.2
            control.reset(
                "stack_dynamic", threshold=threshold, strength=0.75, ridge=0.3
            )
            control.forced = set(range(args.steps))
            control.correct = False
            disabled, _ = invoke()
            with Image.open(
                Path(args.output) / "dense" / "fullset" / task / lang / f"{key}.png"
            ) as dense_ref:
                if not (
                    disabled.size == dense_ref.size
                    and list(disabled.getdata()) == list(dense_ref.getdata())
                ):
                    raise RuntimeError(f"disabled-cache output mismatch: {key}")
            control.reset(
                "stack_dynamic", threshold=threshold, strength=0.75, ridge=0.3
            )
        result_image, elapsed = invoke()
        if args.phase == "validate":
            if args.method == "dense":
                result_image.save(dest)
            record = dict(
                key=key,
                method=args.method,
                disabled_rgb_bitwise_equal=True,
                enabled_finite=bool(
                    torch.isfinite(torch.tensor(list(result_image.getdata())[0])).all()
                ),
                generation_s=elapsed,
            )
            meta.write_text(json.dumps(record, ensure_ascii=False, indent=2))
            print("VALIDATED", args.method, key, round(elapsed, 2), flush=True)
            continue
        result_image.save(dest)
        record = dict(
            key=key,
            task_type=task,
            instruction_language=lang,
            instruction=item["instruction"],
            method=args.method,
            seed=seed,
            steps=args.steps,
            generation_s=elapsed,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        if control:
            record["steps_trace"] = control.rows
            record["calibration_events"] = control.calibration_events
        meta.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        if n % 10 == 0:
            print(args.method, n, len(manifest), round(elapsed, 2), flush=True)
    if control:
        control.close()


if __name__ == "__main__":
    main()
