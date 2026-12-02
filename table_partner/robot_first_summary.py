"""Compare first actions only for matched trials from the same layout."""
import json
from pathlib import Path
import sys

from .robot_first import ACTIONS, DAYS, PARTNERS


def summarize(rows):
    trials = {(r["day"], r["partner"], r["action"]): r for r in rows}
    expected = {(d, p, a) for d in range(1, DAYS + 1) for p in PARTNERS for a in ACTIONS}
    if set(trials) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate robot-first trials")
    days = []
    for day in range(1, DAYS + 1):
        starts = set()
        pairs = {}
        for partner in PARTNERS:
            stage, collect = (trials[day, partner, action] for action in ACTIONS)
            for r in (stage, collect):
                if r["success"]:
                    starts.add(json.dumps([r[k] for k in
                                           ("backend", "seed", "initial", "start_positions")], sort_keys=True))
            pairs[partner] = (collect["completion_steps"] - stage["completion_steps"]
                              if stage["success"] and collect["success"] else None)
        if len(starts) > 1:
            raise ValueError(f"Unmatched decision states on day {day}")
        a, b = pairs.values()
        days.append(dict(day=day, steps_saved_by_staging=pairs,
                         crossover=None if a is None or b is None else a*b < 0))
    failures = [
        dict(day=r["day"], partner=r["partner"], action=r["action"],
             reason=r.get("error") or "Final task goal was not satisfied")
        for r in rows if not r["success"]
    ]
    return dict(successful=len(rows)-len(failures), total=len(rows), days=days, failures=failures)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = [json.loads(line) for partner in PARTNERS
            for line in (folder / f"{partner}.jsonl").read_text().splitlines()]
    report = json.dumps(summarize(rows), indent=2)
    (folder / "summary.json").write_text(report + "\n")
    print(report)
