"""Summarize matched cleanup allocation pairs; positive savings favor join."""
import json
from pathlib import Path
import sys


def summarize(rows):
    profiles = ("load", "washing", "both")
    actions = ("join", "separate")
    indexed = {(r["day"], r["partner"], r["condition"]): r for r in rows}
    expected = {(d, p, a) for d in range(4, 8) for p in profiles for a in actions}
    if len(rows) != 24 or set(indexed) != expected:
        raise ValueError("Expected 24 unique day/partner/allocation trials")
    pairs = []
    for day in range(4, 8):
        starts = set()
        for profile in profiles:
            a, b = [indexed[day, profile, action] for action in actions]
            for row in (a, b):
                if row["policy"] != "forced" or row["routine"] != "cleanup":
                    raise ValueError("Unexpected trial protocol")
                if row["success"]:
                    if row["choice"] != row["condition"]:
                        raise ValueError("Executed allocation differs from assignment")
                    positions = row["start_positions"] if row["backend"] == "habitat" else None
                    starts.add(json.dumps([row["seed"], row["backend"], row["initial"],
                                           positions, row["trace"][0]], sort_keys=True))
            diff = a["steps"] - b["steps"] if a["success"] and b["success"] else None
            winner = None
            if diff is not None:
                winner = "join" if diff < 0 else "separate" if diff > 0 else "tie"
            pairs.append(dict(day=day, partner=profile, join_steps=a.get("steps"),
                              separate_steps=b.get("steps"), faster=winner,
                              steps_saved_by_join=-diff if diff is not None else None))
        if len(starts) > 1:
            raise ValueError(f"Unmatched layout, start positions or common prefix on day {day}")
    winners = [p["faster"] for p in pairs if p["day"] == 5 and p["partner"] in ("washing", "both")]
    crossed = None if None in winners else set(winners) == set(actions)
    return dict(successful=sum(r["success"] for r in rows), pairs=pairs,
                day5_washing_both_crossover=crossed)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    rows = []
    for profile in ("load", "washing", "both"):
        rows.extend(json.loads(line) for line in (directory / f"{profile}.jsonl").read_text().splitlines())
    result = summarize(rows)
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{result['successful']}/24 succeeded; day 5 washing/both crossover: "
          f"{result['day5_washing_both_crossover']}")
