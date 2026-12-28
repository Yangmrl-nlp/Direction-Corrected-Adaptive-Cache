"""COCO2017 CLIP-L/14 cosine x100 and optional ImageReward, case macro."""

import argparse
import os
import statistics
import time
from pathlib import Path
from ..config import digest, read_json, write_json
from ..datasets import load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--metric", choices=["clip", "imagereward"], required=True)
    p.add_argument(
        "--clip-model", help="Local openai/clip-vit-large-patch14 checkpoint"
    )
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from PIL import Image

    if a.metric == "clip":
        if not a.clip_model:
            p.error("--clip-model is required for CLIP")
        from transformers import CLIPModel, CLIPProcessor

        model = (
            CLIPModel.from_pretrained(a.clip_model, local_files_only=True).eval().cuda()
        )
        processor = CLIPProcessor.from_pretrained(a.clip_model, local_files_only=True)
    else:
        import ImageReward as RM

        model = RM.load("ImageReward-v1.0")
    started = time.perf_counter()
    rows = []
    for item in load_manifest(a.manifest, a.seed):
        dest = a.root / "cases" / item["id"] / "stack_dynamic"
        cfg = read_json(dest / "config.json")
        if any(cfg.get(k) != item[k] for k in ("id", "prompt", "seed")):
            raise ValueError("Case mismatch")
        image_path = dest / "image.png"
        sha = digest(image_path)
        if sha != read_json(dest / "complete.json")["media_sha256"]:
            raise ValueError("Changed image")
        with Image.open(image_path) as image, torch.inference_mode():
            image = image.convert("RGB")
            if a.metric == "clip":
                inputs = processor(
                    text=[item["prompt"]],
                    images=[image],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                ).to("cuda")
                output = model(**inputs)
                score = float((output.image_embeds * output.text_embeds).sum()) * 100
            else:
                value = model.score(item["prompt"], [image])
                score = float(value if isinstance(value, (int, float)) else value[0])
        rows.append(dict(id=item["id"], score=score, media_sha256=sha))
    write_json(
        a.root / f"analysis/{a.metric}.json",
        dict(
            metric=a.metric,
            n=len(rows),
            complete=True,
            mean=statistics.mean(row["score"] for row in rows),
            rows=rows,
            evaluation_s=time.perf_counter() - started,
        ),
    )
