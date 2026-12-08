"""Combine independent runs without silently double-counting overlapping trials."""

import argparse
import hashlib
import json
from pathlib import Path
from .run_two_rooms import aggregate


def combine(paths):
    indexed = {}
    for path in paths:
        for line in (path / "episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["phase"] != "evaluation":
                continue
            key = (
                row["backend"],
                row["scenario"],
                row["seed"],
                row["day"],
                row["partner"],
                row["condition"],
            )
            if key in indexed:
                raise ValueError(f"Overlapping evaluation cell {key}")
            indexed[key] = row
    rows = list(indexed.values())
    if not rows or len({r["backend"] for r in rows}) != 1:
        raise ValueError("Expected runs from a single backend")
    report = aggregate(rows)
    report["backend"] = rows[0]["backend"]
    stability = []
    for scenario, day in sorted({(r["scenario"], r["day"]) for r in rows}):
        group = [
            r
            for r in report["forced_checks"]
            if r["scenario"] == scenario and r["day"] == day
        ]
        poses = {
            hashlib.sha256(
                json.dumps(r["initial"], sort_keys=True).encode()
            ).hexdigest()
            for r in rows
            if r["scenario"] == scenario and r["day"] == day and "initial" in r
        }
        # Require the same partner-specific direction, not just any switch.
        patterns = {json.dumps(r["winners"], sort_keys=True) for r in group}
        stability.append(
            dict(
                scenario=scenario,
                day=day,
                seeds=[r["seed"] for r in group],
                different_starts=len(poses),
                passes_calibration=(
                    len(poses) >= 2
                    and len(group) >= 2
                    and len(patterns) == 1
                    and all(r["crossover"] for r in group)
                ),
            )
        )
    report["stability"] = stability
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(combine(args.runs), indent=2))
