"""Score cached Qwen choices with the current or the other partner's history."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .robot_first import ACTIONS, DAYS, PARTNERS
from .robot_first_summary import summarize


def compare(decisions, forced):
    summarize(forced)
    trials = {(r["day"], r["partner"], r["action"]): r for r in forced}
    cached = {(r["day"], r["partner"], r["history_days"]): r for r in decisions}
    expected = {(d, p, n) for d in range(1, DAYS+1) for p in PARTNERS for n in (0, 1, 3)}
    if set(cached) != expected or len(cached) != len(decisions):
        raise ValueError("Expected one decision per layout, partner and history length")
    comparisons = []
    for day in range(1, DAYS+1):
        for partner in PARTNERS:
            other = next(p for p in PARTNERS if p != partner)
            pair = {a: trials[day, partner, a] for a in ACTIONS}
            for n in (1, 3):
                own = cached[day, partner, n]
                swapped = cached[day, other, n]
                baseline = cached[day, partner, 0]
                for row in (own, swapped, baseline):
                    source = row["partner"]
                    past = [trials[d, source, ACTIONS[(d-1) % 2]]
                            for d in range(1, DAYS+1) if d != day][:row["history_days"]]
                    history = [dict(first_action=r["action"], observed_response=r.get("response", "unobserved"))
                               for r in past]
                    if row["observation"] != dict(dishes=own["observation"]["dishes"], previous_days=history):
                        raise ValueError(f"Scene or history mismatch for {day}, {source}")
                    actual = trials[day, source, row["choice"]]
                    if (actual.get("initial") != row["observation"]["dishes"]
                            or actual["success"] != row["success"]
                            or actual.get("completion_steps") != row["completion_steps"]):
                        raise ValueError("Cached decisions and forced outcomes disagree")
                record = dict(day=day, partner=partner, history_days=n,
                              complete_pair=all(r["success"] for r in pair.values()),
                              histories_differ=own["observation"] != swapped["observation"])
                for label, row in (("own", own), ("swapped", swapped), ("none", baseline)):
                    action = row["choice"]
                    outcome = pair[action]
                    record[label] = dict(choice=action, success=outcome["success"],
                                         steps=outcome.get("completion_steps") if outcome["success"] else None)
                comparisons.append(record)
    summary = {}
    for n in (1, 3):
        group = [r for r in comparisons if r["history_days"] == n]
        valid = [r for r in group if r["complete_pair"]]
        summary[n] = dict(total=len(group), complete_pairs=len(valid),
                          different_histories=sum(r["histories_differ"] for r in group),
                          successes={k: sum(r[k]["success"] for r in group) for k in ("own","swapped","none")},
                          mean_steps_saved_with_own={
                              k: mean(r[k]["steps"] - r["own"]["steps"] for r in valid) if valid else None
                              for k in ("swapped", "none")})
    return dict(summary=summary, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_run", type=Path)
    args = parser.parse_args()
    run = args.qwen_run
    meta = json.loads((run / "summary.json").read_text())
    source = Path(meta["forced_run"])
    forced = [json.loads(line) for p in PARTNERS for line in (source / f"{p}.jsonl").read_text().splitlines()]
    if any(r["seed"] != meta["seed"] or r["backend"] != "habitat" or r["routine"] != "robot_first" for r in forced):
        raise ValueError("Expected the matching robot-first Habitat run")
    report = compare([json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()], forced)
    output = run / "partner_history_comparison.json"
    output.write_text(json.dumps(dict(model=meta["model"], seed=meta["seed"], **report), indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(output)


if __name__ == "__main__":
    main()
