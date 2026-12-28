#!/usr/bin/env python3
"""DCA² generation, evaluation and experiment utilities."""

import argparse
import importlib
import sys
from importlib import metadata

COMMANDS = {
    "generate": "DCA_Cache.general.stack_experiment",
    "shard": "DCA_Cache.datasets",
    "fidelity": "DCA_Cache.metrics.fidelity",
    "coco": "DCA_Cache.metrics.coco",
    "vbench": "DCA_Cache.metrics.vbench",
    "audit": "DCA_Cache.audit",
}


def doctor():
    """Report installed versions without loading any inference libraries."""
    for name in (
        "torch",
        "diffusers",
        "transformers",
        "triton",
        "lpips",
        "imageio",
        "scikit-image",
    ):
        try:
            print(name, metadata.version(name))
        except metadata.PackageNotFoundError:
            print(name, "NOT INSTALLED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*COMMANDS, "doctor"])
    parser.add_argument(
        "options",
        nargs=argparse.REMAINDER,
        help="Pass --help after a command for details",
    )
    args = parser.parse_args()
    if args.command == "doctor":
        argparse.ArgumentParser(
            prog=f"{parser.prog} doctor", description=doctor.__doc__
        ).parse_args(args.options)
        doctor()
        return
    sys.argv = [f"{parser.prog} {args.command}", *args.options]
    importlib.import_module(COMMANDS[args.command]).main()


if __name__ == "__main__":
    main()
