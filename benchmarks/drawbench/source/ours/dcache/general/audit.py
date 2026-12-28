"""Bitwise decoded-output migration evidence against hand-adapted gate reuse."""

import argparse
import collections
from pathlib import Path
from ..config import read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    args = p.parse_args()
    import torch

    torch.set_num_threads(4)
    root = Path(args.root)
    records = []
    for candidate in sorted(root.glob("*/native_gate_*/complete.json")):
        path = candidate.parent
        reference = path.parent / "fixed_gate"
        cfg, refcfg = (
            read_json(path / "config.json"),
            read_json(reference / "config.json"),
        )
        for key in (
            "model",
            "prompt",
            "seed",
            "steps",
            "height",
            "width",
            "frames",
            "guidance",
            "shift",
            "solver",
            "band",
            "forced_full",
        ):
            assert cfg.get(key) == refcfg.get(key), (path, key)
        name = "image.pt" if cfg["backend"] == "flux" else "video.pt"
        x = torch.load(path / name, weights_only=True)
        y = torch.load(reference / name, weights_only=True)
        complete = read_json(candidate)
        base = read_json(reference / "complete.json")
        equal = x.dtype == y.dtype and torch.equal(x, y)
        steps = read_json(path / "steps.json")
        by_block = {}
        for r in steps:
            for s in r.get("native_shell", []):
                key = (r["branch"], s["layer"])
                if (
                    key not in by_block
                    or s["cache_bytes"] > by_block[key]["cache_bytes"]
                ):
                    by_block[key] = s
        cuts = list(by_block.values())
        row = dict(
            case=path.parent.name,
            mode=path.name,
            bitwise_equal=equal,
            max_abs=float((x - y).abs().max()),
            reference=str(reference / name),
            generation_s=complete["generation_s"],
            manual_generation_s=base["generation_s"],
            same_regular_block_count=complete["computed_blocks"]
            == base["computed_blocks"],
            setup_extra_native_blocks=complete["setup_extra_native_blocks"],
            cache_bytes=sum(s["cache_bytes"] for s in cuts),
            cuts_per_block=dict(collections.Counter(s["cuts"] for s in cuts)),
            shell_operations=dict(collections.Counter(s["shell_ops"] for s in cuts)),
        )
        write_json(path / "migration_audit.json", row)
        print("AUDIT", row, flush=True)
        assert equal and row["same_regular_block_count"], row
        records.append(row)
        del x, y
    write_json(root / "migration_audits.json", records)


if __name__ == "__main__":
    main()
