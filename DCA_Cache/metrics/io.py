import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def identity(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def stable_metadata(value):
    """Canonicalize only Diffusers' unordered bookkeeping; keep numeric arrays."""
    if isinstance(value, dict):
        return {
            k: (
                sorted(v)
                if k == "_use_default_values" and isinstance(v, (list, tuple, set))
                else stable_metadata(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [stable_metadata(v) for v in value]
    return value


def assert_case(reference, candidate):
    for field in ("id", "prompt", "seed"):
        if candidate.get(field) != reference[field]:
            raise ValueError(f"Paired case mismatch: {field}")
