#!/usr/bin/env python3
"""Resumable local VIEScore evaluation using the official GEdit-Bench prompts."""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def as_png_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class SGLangJudge:
    def __init__(self, endpoint, model_name):
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name

    def chat(self, images, prompt):
        import requests

        content = [
            {"type": "image_url", "image_url": {"url": as_png_data_url(im)}}
            for im in images
        ]
        content.append({"type": "text", "text": prompt})
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": int(os.environ.get("GED_MAX_TOKENS", "160")),
        }
        response = requests.post(
            self.endpoint + "/v1/chat/completions", json=payload, timeout=600
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


def strict_score(raw):
    text = raw.strip()
    delimiter = "||V^=^V||"
    if text.count(delimiter) == 2:
        text = text.split(delimiter)[1].strip()
    else:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
        left, right = text.find("{"), text.rfind("}")
        if left >= 0 and right > left:
            text = text[left : right + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Preserve the model's explicit score list when only its free-form
        # reasoning field has malformed JSON punctuation.
        match = re.search(r'["\']?score["\']?\s*:\s*\[([0-9,\s]+)\]', text)
        if not match:
            raise
        scores = [int(v) for v in re.findall(r"\d+", match.group(1))]
        if not scores or any(v < 0 or v > 10 for v in scores):
            raise ValueError("malformed output contains invalid explicit scores")
        reason = re.search(
            r'["\']?reasoning["\']?\s*:?\s*["\'](.*?)["\']\s*[,}]', text, re.S
        )
        data = {
            "score": scores,
            "reasoning": reason.group(1)
            if reason
            else "recovered explicit score list from malformed JSON",
        }
    scores = data.get("score") if isinstance(data, dict) else None
    if not isinstance(scores, list):
        scores = [scores] if isinstance(scores, (int, float)) else None
    if not scores or any(
        not isinstance(v, (int, float)) or not 0 <= v <= 10 for v in scores
    ):
        raise ValueError("judge output has no numeric score list in [0,10]")
    return min(float(v) for v in scores), data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--endpoint", default="http://127.0.0.1:32080")
    p.add_argument(
        "--dataset",
        required=True,
        help="Local GEditBench dataset directory (load_from_disk format)",
    )
    p.add_argument(
        "--images-root",
        required=True,
        help="Generation root containing <method>/fullset/<task>/<language>/<key>.png",
    )
    p.add_argument("--out", required=True, help="Output directory for judge responses")
    p.add_argument(
        "--viescore-root",
        required=True,
        help="Path to official Step1X-Edit/GEdit-Bench checkout",
    )
    p.add_argument("--judge-model", default="Qwen2.5-VL-72B-Instruct-AWQ")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.dataset = str(Path(args.dataset).expanduser().resolve())
    args.images_root = str(Path(args.images_root).expanduser().resolve())
    args.out = str(Path(args.out).expanduser().resolve())
    from PIL import Image
    from datasets import load_from_disk

    # Import the benchmark's own prompt definitions and retain its scoring instructions.
    bench = str(Path(args.viescore_root).expanduser().resolve())
    if not (Path(bench) / "viescore" / "vie_prompts.py").is_file():
        p.error(f"official VIEScore prompt file not found under {bench}")
    os.chdir(bench)
    sys.path.insert(0, bench)
    sys.path.insert(0, str(Path(bench) / "viescore"))
    import vie_prompts

    context = vie_prompts._context_no_delimit
    sc_template = "\n".join(
        [
            context,
            vie_prompts._prompts_0shot_two_image_edit_rule,
            vie_prompts._prompts_0shot_tie_rule_SC,
        ]
    )
    pq_template = "\n".join([context, vie_prompts._prompts_0shot_rule_PQ])
    model = SGLangJudge(args.endpoint, args.judge_model)
    rows = load_from_disk(args.dataset)
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))

    for method in args.methods:
        outdir = Path(args.out) / method
        outdir.mkdir(parents=True, exist_ok=True)
        result_file = outdir / "scores.jsonl"
        raw_file = outdir / "raw_judgments.jsonl"
        done = set()
        if result_file.exists():
            for line in result_file.read_text().splitlines():
                try:
                    row = json.loads(line)
                    if row.get("status") == "ok" or not args.retry_errors:
                        done.add(row["sample_id"])
                except Exception:
                    pass
        pending = []
        for row in rows:
            sid = f"{row['task_type']}|{row['instruction_language']}|{row['key']}"
            if sid in done:
                continue
            pending.append((sid, row))

        write_lock = threading.Lock()

        def evaluate_one(job):
            sid, row = job
            image_path = (
                Path(args.images_root)
                / method
                / "fullset"
                / row["task_type"]
                / row["instruction_language"]
                / f"{row['key']}.png"
            )
            result = {
                "sample_id": sid,
                "key": row["key"],
                "task_type": row["task_type"],
                "instruction_language": row["instruction_language"],
                "intersection_exist": row["Intersection_exist"],
                "edited_image": str(image_path),
                "instruction": row["instruction"],
            }
            try:
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                src = row["input_image_raw"].convert("RGB")
                edited = Image.open(image_path).convert("RGB")

                def fit512(im):
                    ratio = im.width / im.height
                    width_f = math.sqrt(512 * 512 * ratio)
                    height_f = width_f / ratio
                    return im.resize((int(width_f), int(height_f)))

                src, edited = fit512(src), fit512(edited)
                sc_prompt = sc_template.replace("<instruction>", row["instruction"])
                pq_prompt = pq_template
                raw_sc = raw_pq = None
                for attempt in range(3):
                    try:
                        raw_sc = model.chat([src, edited], sc_prompt)
                        sc, sc_data = strict_score(raw_sc)
                        raw_pq = model.chat([edited], pq_prompt)
                        pq, pq_data = strict_score(raw_pq)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 * (attempt + 1))
                result.update(
                    {
                        "status": "ok",
                        "SC": sc,
                        "PQ": pq,
                        "OS": math.sqrt(sc * pq),
                        "sc_reasoning": sc_data.get("reasoning"),
                        "pq_reasoning": pq_data.get("reasoning"),
                    }
                )
                raw = {"sample_id": sid, "SC_raw": raw_sc, "PQ_raw": raw_pq}
            except Exception as exc:
                result.update({"status": "error", "error": repr(exc)})
                raw = {
                    "sample_id": sid,
                    "error": repr(exc),
                    "SC_raw": locals().get("raw_sc"),
                    "PQ_raw": locals().get("raw_pq"),
                }
            with write_lock:
                with result_file.open("a") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                with raw_file.open("a") as f:
                    f.write(json.dumps(raw, ensure_ascii=False) + "\n")
            return result

        completed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_one, job) for job in pending]
            for future in as_completed(futures):
                result = future.result()
                completed += 1
                if completed % 10 == 0 or result["status"] != "ok":
                    print(
                        json.dumps(
                            {
                                "method": method,
                                "completed_this_run": completed,
                                "total_this_run": len(pending),
                                "sample_id": result["sample_id"],
                                "status": result["status"],
                                "SC": result.get("SC"),
                                "PQ": result.get("PQ"),
                                "error": result.get("error"),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
