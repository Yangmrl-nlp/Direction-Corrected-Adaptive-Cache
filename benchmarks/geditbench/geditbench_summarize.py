#!/usr/bin/env python3
"""Summarize per-sample VIEScore SC/PQ/OS results with category-macro means."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

CATEGORIES = [
    "background_change",
    "color_alter",
    "material_alter",
    "motion_change",
    "ps_human",
    "style_change",
    "subject-add",
    "subject-remove",
    "subject-replace",
    "text_change",
    "tone_transfer",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        required=True,
        help="Directory containing one subdirectory per method",
    )
    args = parser.parse_args()
    root = Path(args.results_root).expanduser().resolve()
    if not root.is_dir():
        parser.error(f"results directory does not exist: {root}")

    for method_dir in sorted(root.iterdir()):
        path = method_dir / "scores.jsonl"
        if not path.exists():
            continue
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        latest = {}
        for row in rows:
            sid = row["sample_id"]
            previous = latest.get(sid)
            if (
                previous is None
                or row.get("status") == "ok"
                or previous.get("status") != "ok"
            ):
                latest[sid] = row
        rows = list(latest.values())
        good = [row for row in rows if row.get("status") == "ok"]
        groups = defaultdict(list)
        for row in good:
            groups[(row["instruction_language"], row["task_type"])].append(row)

        summary = {
            "method": method_dir.name,
            "n_scored": len(good),
            "n_errors": len(rows) - len(good),
            "n_rows": len(rows),
            "by_language_macro_categories": {},
        }
        for lang in ("cn", "en"):
            categories, by_category = [], {}
            for category in CATEGORIES:
                values = groups.get((lang, category), [])
                if not values:
                    by_category[category] = {"n": 0, "SC": None, "PQ": None, "OS": None}
                    continue
                item = {"n": len(values)}
                item.update(
                    {
                        key: sum(float(row[key]) for row in values) / len(values)
                        for key in ("SC", "PQ", "OS")
                    }
                )
                by_category[category] = item
                categories.append(item)
            summary["by_language_macro_categories"][lang] = {
                "categories_present": len(categories),
                "n": sum(item["n"] for item in categories),
                **{
                    key: (
                        sum(item[key] for item in categories) / len(categories)
                        if categories
                        else None
                    )
                    for key in ("SC", "PQ", "OS")
                },
                "categories": by_category,
            }
        (method_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            json.dumps(
                {
                    "method": summary["method"],
                    "scored": len(good),
                    "errors": len(rows) - len(good),
                    "cn_macro_OS": summary["by_language_macro_categories"]["cn"]["OS"],
                    "en_macro_OS": summary["by_language_macro_categories"]["en"]["OS"],
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
