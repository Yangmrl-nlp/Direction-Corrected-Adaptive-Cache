#!/usr/bin/env python3
"""Resumable dense FLUX DrawBench generation and offline image-text evaluation."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def prepare(args):
    with Path(args.csv).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200, f"Expected 200 DrawBench rows, got {len(rows)}"
    assert all(r["Prompts"].strip() and r["Category"].strip() for r in rows)
    manifest = [
        dict(
            id=f"drawbench_{i:03d}",
            index=i,
            prompt=r["Prompts"],
            category=r["Category"],
            seed=args.seed + i,
        )
        for i, r in enumerate(rows)
    ]
    config = dict(
        model=args.model,
        method="dense",
        steps=args.steps,
        width=args.width,
        height=args.height,
        guidance=args.guidance,
        dtype="bfloat16",
        max_sequence_length=512,
        images_per_prompt=1,
        seed_policy="base_seed + CSV row index",
        base_seed=args.seed,
        source_csv=str(Path(args.csv).resolve()),
        source_csv_sha256=digest(args.csv),
        runner_sha256=digest(__file__),
        timing="synchronized prompt encoding + denoising + VAE; excludes load, warmup, PNG export and metrics",
    )
    for name, value in [("config.json", config), ("manifest.json", manifest)]:
        path = Path(args.output) / name
        if path.exists():
            assert read(path) == value, f"Refusing to change existing {path}"
        else:
            write(path, value)
    print("PREPARED", len(manifest), config, flush=True)


def generate(args):
    import torch
    from diffusers import FluxPipeline
    import diffusers
    import transformers

    root = Path(args.output)
    cfg = read(root / "config.json")
    items = [
        r
        for r in read(root / "manifest.json")
        if r["index"] % args.shards == args.shard
    ]
    torch.set_num_threads(8)
    pending = [
        r for r in items if not (root / "images" / r["id"] / "complete.json").exists()
    ]
    if not pending:
        print("SHARD_ALREADY_COMPLETE", args.shard, flush=True)
        return
    lock = root / f"shard_{args.shard}.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        print(
            "LOADING",
            args.shard,
            "cuda",
            os.environ.get("CUDA_VISIBLE_DEVICES"),
            flush=True,
        )
        start = time.perf_counter()
        pipe = FluxPipeline.from_pretrained(
            cfg["model"], torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        versions = dict(
            torch=torch.__version__,
            diffusers=diffusers.__version__,
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),
        )
        write(root / f"shard_{args.shard}_environment.json", versions)
        print("MODEL_LOADED_SECONDS", time.perf_counter() - start, flush=True)
        with torch.inference_mode():
            pipe(
                "A red apple on a wooden table.",
                num_inference_steps=2,
                height=cfg["height"],
                width=cfg["width"],
                guidance_scale=cfg["guidance"],
                max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(1729),
            )
        torch.cuda.synchronize()
        for item in pending:
            dest = root / "images" / item["id"]
            dest.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            print("START", item["id"], flush=True)
            with torch.inference_mode():
                image = pipe(
                    item["prompt"],
                    num_inference_steps=cfg["steps"],
                    height=cfg["height"],
                    width=cfg["width"],
                    guidance_scale=cfg["guidance"],
                    max_sequence_length=512,
                    generator=torch.Generator("cpu").manual_seed(item["seed"]),
                ).images[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            image_path = dest / "image.png"
            image.save(image_path)
            record = dict(
                **item,
                generation_s=elapsed,
                image_sha256=digest(image_path),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            write(dest / "complete.json", record)
            print("COMPLETE", item["id"], f"{elapsed:.3f}s", flush=True)
        write(root / f"shard_{args.shard}_done.json", dict(count=len(items)))
    finally:
        lock.unlink(missing_ok=True)


def evaluate(args):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor, BertTokenizer
    import transformers
    import importlib.metadata
    import ImageReward as reward
    import ImageReward.models.BLIP.blip_pretrain as blip_pretrain

    torch.set_num_threads(8)
    root = Path(args.output)
    items = read(root / "manifest.json")
    if args.limit:
        items = items[: args.limit]
    metric_root = root / ("metrics_smoke" if args.limit else "metrics")
    assert all((root / "images" / r["id"] / "complete.json").exists() for r in items), (
        "Generation incomplete"
    )

    # ImageReward's official tokenizer is bert-base-uncased + [DEC]/[ENC].
    # Point its loader to the pinned local tokenizer, retaining the same IDs.
    def local_tokenizer():
        tok = BertTokenizer.from_pretrained(args.bert, local_files_only=True)
        tok.add_special_tokens({"bos_token": "[DEC]"})
        tok.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
        tok.enc_token_id = tok.additional_special_tokens_ids[0]
        return tok

    blip_pretrain.init_tokenizer = local_tokenizer
    ir = reward.ImageReward(device="cuda", med_config=args.med_config)
    state = torch.load(args.reward, map_location="cpu", weights_only=True)
    load_result = ir.load_state_dict(state, strict=True)
    print("REWARD_CHECKPOINT_LOADED", load_result, flush=True)
    del state
    ir = ir.to("cuda").eval()
    clip = CLIPModel.from_pretrained(args.clip, local_files_only=True).to("cuda").eval()
    processor = CLIPProcessor.from_pretrained(args.clip, local_files_only=True)
    metric_config = dict(
        image_reward="Official ImageReward 1.0 normalized score, image-reward package 1.5",
        image_reward_checkpoint_sha256=digest(args.reward),
        image_reward_med_config_sha256=digest(args.med_config),
        clip_model=str(Path(args.clip).resolve()),
        clip_backbone="OpenAI ViT-L/14",
        clip_weight_sha256=digest(Path(args.clip) / "pytorch_model.bin"),
        bert_vocab_sha256=digest(Path(args.bert) / "vocab.txt"),
        runner_sha256=digest(__file__),
        torch=torch.__version__,
        transformers=transformers.__version__,
        image_reward_package=importlib.metadata.version("image-reward"),
        clipscore_formula="2.5 * max(cosine(normalized image embedding, normalized text embedding), 0)",
        clip_cosine_x100_formula="100 * raw cosine (additional column, different scale)",
        clip_text_max_tokens=77,
        image_reward_text_max_tokens=35,
        text_prefix="none; original DrawBench prompt is scored",
        aggregation="one image per prompt; overall arithmetic mean over all 200 prompts; category means also reported",
        dense_reference_required=False,
    )
    if (metric_root / "config.json").exists():
        assert read(metric_root / "config.json") == metric_config, (
            "Metric configuration changed; use a separate metric directory"
        )
    else:
        write(metric_root / "config.json", metric_config)
    rows = []
    for item in items:
        image_path = root / "images" / item["id"] / "image.png"
        assert (
            digest(image_path)
            == read(image_path.parent / "complete.json")["image_sha256"]
        )
        dest = metric_root / "per_image" / f"{item['id']}.json"
        if dest.exists():
            rows.append(read(dest))
            continue
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        clip_n = len(processor.tokenizer(item["prompt"], truncation=False)["input_ids"])
        ir_n = len(ir.blip.tokenizer(item["prompt"], truncation=False)["input_ids"])
        inputs = processor(
            text=[item["prompt"]],
            images=[image],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        with torch.inference_mode():
            out = clip(**inputs)
            cosine = torch.nn.functional.cosine_similarity(
                out.image_embeds.float(), out.text_embeds.float()
            ).item()
            score = float(ir.score(item["prompt"], str(image_path)))
        assert math.isfinite(score) and math.isfinite(cosine)
        row = dict(
            **item,
            image_reward=score,
            clip_cosine=cosine,
            clipscore=2.5 * max(cosine, 0),
            clip_cosine_x100=100 * cosine,
            clip_token_count=clip_n,
            clip_truncated=clip_n > 77,
            image_reward_token_count=ir_n,
            image_reward_truncated=ir_n > 35,
        )
        write(dest, row)
        rows.append(row)
        print(
            "SCORED",
            item["id"],
            "ImageReward",
            score,
            "CLIPScore",
            row["clipscore"],
            flush=True,
        )
    if args.limit:
        print("SMOKE_OK", len(rows), flush=True)
    else:
        aggregate(root, rows)


def aggregate(root, rows):
    keys = ["image_reward", "clipscore", "clip_cosine", "clip_cosine_x100"]

    def summarize(group):
        return dict(
            count=len(group),
            **{key: statistics.mean(r[key] for r in group) for key in keys},
        )

    summary = summarize(rows)
    summary["clip_truncated_prompts"] = sum(r["clip_truncated"] for r in rows)
    summary["image_reward_truncated_prompts"] = sum(
        r["image_reward_truncated"] for r in rows
    )
    summary["by_category"] = {
        c: summarize([r for r in rows if r["category"] == c])
        for c in sorted({r["category"] for r in rows})
    }
    times = [
        read(root / "images" / r["id"] / "complete.json")["generation_s"] for r in rows
    ]
    summary["mean_generation_s"] = statistics.mean(times)
    summary["sum_generation_s"] = sum(times)
    summary["single_worker_qps_from_mean_latency"] = 1 / summary["mean_generation_s"]
    summary["status"] = "complete" if len(rows) == 200 else "partial"
    write(root / "metrics" / "summary.json", summary)
    write(root / "metrics" / "per_image.json", rows)
    with (root / "metrics" / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("FINAL_SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "generate", "evaluate"])
    p.add_argument("--output", required=True)
    p.add_argument("--csv")
    p.add_argument("--model", default=os.environ.get("FLUX_MODEL"))
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--guidance", type=float, default=3.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate first N images into metrics_smoke only",
    )
    p.add_argument("--clip", default=os.environ.get("CLIP_MODEL"))
    weights = os.environ.get("DRAWBENCH_WEIGHTS", "")
    p.add_argument(
        "--reward",
        default=os.environ.get("IMAGEREWARD_WEIGHTS")
        or (weights + "/ImageReward.pt" if weights else None),
    )
    p.add_argument(
        "--med-config",
        default=os.environ.get("IMAGEREWARD_MED_CONFIG")
        or (weights + "/med_config.json" if weights else None),
    )
    p.add_argument(
        "--bert",
        default=os.environ.get("IMAGEREWARD_BERT")
        or (weights + "/bert-base-uncased" if weights else None),
    )
    args = p.parse_args()
    assert args.width % 16 == 0 and args.height % 16 == 0
    assert 0 <= args.shard < args.shards
    if args.action == "prepare" and not args.csv:
        p.error("prepare requires --csv with the DrawBench prompt CSV")
    if args.action == "generate" and not args.model:
        p.error("generate requires --model or FLUX_MODEL")
    if args.action == "evaluate":
        required = {"--clip": args.clip}
        if args.reward or args.med_config or args.bert:
            required.update(
                {
                    "--reward": args.reward,
                    "--med-config": args.med_config,
                    "--bert": args.bert,
                }
            )
        missing = [name for name, value in required.items() if not value]
        if missing:
            p.error("evaluate missing " + ", ".join(missing) + "; see benchmark README")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
