#!/usr/bin/env python3
"""Fail if a change touches a path that is off limits while the Streamlit app is live.

AGENTS.md §2. Usage: python scripts/check_offlimits.py <base-ref>   (e.g. origin/main)
Lists the files changed between the merge base of <base-ref> and HEAD.
"""
from __future__ import annotations

import subprocess
import sys

OFF_LIMITS_DIRS = ("streamlit_app/", ".streamlit/", "outputs/")
OFF_LIMITS_FILES = {"requirements.txt", "Dockerfile", "apprunner.yaml", "build_maturity_index.py",
                    "impact_score_generator.py", "Input_scores.csv", "domains.csv"}


def off_limits(path: str) -> bool:
    return path in OFF_LIMITS_FILES or path.startswith(OFF_LIMITS_DIRS)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    changed = subprocess.run(["git", "diff", "--name-only", "--no-renames", f"{argv[1]}...HEAD"],
                             capture_output=True, text=True, check=True).stdout.split()
    hits = [p for p in changed if off_limits(p)]
    if hits:
        print("This change touches paths that are off limits while Streamlit is live (AGENTS.md §2):")
        for p in hits:
            print(f"  {p}")
        print("Only a change Ratko asked for in writing may touch them; he marks the PR 'off-limits-approved'.")
        return 1
    print(f"off-limits guard: {len(changed)} changed file(s), none off limits")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
