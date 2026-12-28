#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare GEditBench images and a generation manifest"
    )
    parser.add_argument(
        "--dataset", required=True, help="GEditBench dataset in load_from_disk format"
    )
    parser.add_argument(
        "--output", required=True, help="Directory for resized inputs and manifest.json"
    )
    args = parser.parse_args()

    from PIL import Image
    from datasets import load_from_disk

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dataset = load_from_disk(args.dataset)
    rows = []
    for item in dataset:
        key = item["key"]
        path = out / "inputs" / f"{key}_{item['instruction_language']}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        image = item["input_image_raw"].convert("RGB")
        scale = math.sqrt((512 * 512) / float(image.width * image.height))
        width = max(64, int(round(image.width * scale / 16) * 16))
        height = max(64, int(round(image.height * scale / 16) * 16))
        image.resize((width, height), Image.Resampling.LANCZOS).save(
            path, quality=96, subsampling=0
        )
        row = {
            name: item[name]
            for name in (
                "task_type",
                "key",
                "instruction",
                "instruction_language",
                "Intersection_exist",
            )
        }
        row["image_path"] = str(path.resolve())
        rows.append(row)
    (out / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + chr(10)
    )
    print("wrote", len(rows), "samples to", out)


if __name__ == "__main__":
    main()
