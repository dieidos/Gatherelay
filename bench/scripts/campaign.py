#!/usr/bin/env python3
"""Run the published protocol on any platform.

    python bench/scripts/campaign.py --directory bench/results/<name>

It freezes one binary with the `measure` profile, then runs that binary's `--campaign`, which writes the manifest first
and one reading per arm. It decides nothing: the verdict comes from `cooperation --verdict-from <directory>`.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARENA = ROOT / ".builds" / "campaign"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directory", required=True, help="where the readings are written")
    parser.add_argument("--no-build", action="store_true", help="reuse the frozen binary")
    args = parser.parse_args()

    env = {**os.environ, "CARGO_TARGET_DIR": str(ARENA)}
    if not args.no_build:
        subprocess.run(
            ["cargo", "build", "--profile", "measure", "-p", "gatherelay-harness", "--bin", "cooperation"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    binary = ARENA / "measure" / ("cooperation.exe" if os.name == "nt" else "cooperation")
    done = subprocess.run([str(binary), "--campaign", args.directory], cwd=ROOT).returncode
    if done == 0:
        print(f"Pronounce the verdict with: {binary} --verdict-from {args.directory}", file=sys.stderr)
    return done


if __name__ == "__main__":
    sys.exit(main())
