"""Exact released per-record aggregation, including invalid-answer rules."""

import json
import math
import os
from pathlib import Path

CATEGORIES = dict(
    Creativity=["Composition", "Diversity"],
    Commonsense=["Instance_Preservation", "Motion_Rationality"],
    Controllability=[
        "Camera_Motion",
        "Complex_Landscape",
        "Complex_Plot",
        "Dynamic_Attribute",
        "Dynamic_Spatial_Relationship",
        "Human_Interaction",
        "Motion_Order_Understanding",
    ],
    Human_Fidelity=["Human_Anatomy", "Human_Clothes", "Human_Identity"],
    Physics=["Material", "Mechanics", "Multi-View_Consistency", "Thermotics"],
)
FILTER_INVALID = {
    "Human_Clothes",
    "Human_Identity",
    "Material",
    "Mechanics",
    "Thermotics",
    "Multi-View_Consistency",
    "Motion_Order_Understanding",
}


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    os.replace(tmp, p)


def dimension_score(dim, records):
    assert records
    values = [float(r["video_results"]) for r in records]
    assert all(math.isfinite(v) for v in values)
    if dim not in FILTER_INVALID:
        assert all(v != -1 for v in values), (dim, "Unexpected invalid sentinel")
        return sum(values) / len(values)
    valid = [v for v in values if v != -1]
    if dim == "Motion_Order_Understanding" and len(values) - len(valid) > 0.9 * len(
        values
    ):
        return 0.0
    if not valid:
        return None
    return sum(valid) / len(valid)


def summarize(records, expected):
    scores = {}
    coverage = {}
    for dim, wanted in expected.items():
        rows = records[dim]
        actual = [r["case_id"] for r in rows]
        assert len(actual) == len(set(actual)), (dim, "Duplicate judge records")
        assert set(actual) == set(wanted), (
            dim,
            "Coverage mismatch",
            len(actual),
            len(wanted),
        )
        scores[dim] = dimension_score(dim, rows)
        coverage[dim] = dict(
            records=len(rows),
            valid=sum(r["video_results"] != -1 for r in rows),
            reused=sum(r.get("provenance") == "reused" for r in rows),
        )
    cats = {
        name: sum(scores[d] for d in ds) / len(ds)
        for name, ds in CATEGORIES.items()
        if all(scores.get(d) is not None for d in ds)
    }
    total = sum(cats.values()) / 5 if len(cats) == 5 and len(scores) == 18 else None
    return dict(dimensions=scores, categories=cats, total=total, coverage=coverage)


def expected_records(items):
    dims = sorted(d for ds in CATEGORIES.values() for d in ds)
    return {
        dim: [
            c["id"]
            for c in items
            if dim in c["dimensions"]
            and (c["seed_index"] == 0 if dim == "Diversity" else c["seed_index"] < 3)
        ]
        for dim in dims
    }
