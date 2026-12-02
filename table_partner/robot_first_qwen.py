"""Evaluate Qwen's first decision against measured Habitat action outcomes."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from .qwen import MODEL, choose_qwen
from .robot_first import ACTIONS, DAYS, PARTNERS
from .robot_first_summary import summarize

PROMPT = """You are clearing dishes with the same person. Minimize team completion time.
Choose your first action: stage_cup delivers the dirty cup to the faucet;
collect_plate carries a plate to the kitchen table. The person then starts their
work while you continue clearing dishes. Only the person can wash the cup.
previous_days are observed interactions with this same person, oldest first.
Return exactly one JSON object with decision equal to stage_cup or collect_plate."""


def evaluate(rows, decide, out):
    summarize(rows)  # Check the complete forced design and matched starting states.
    if any(r["routine"] != "robot_first" or r["backend"] != "habitat" for r in rows):
        raise ValueError("Expected forced robot-first Habitat results")
    if len({r["seed"] for r in rows}) != 1:
        raise ValueError("Expected one forced-run seed")
    trials = {(r["day"], r["partner"], r["action"]): r for r in rows}
    decisions = []
    for day in range(1, DAYS + 1):
        for partner in PARTNERS:
            evidence = []
            for other in range(1, DAYS + 1):
                if other == day:
                    continue
                # Preassigned exploration schedule; never choose evidence by runtime.
                r = trials[other, partner, ACTIONS[(other-1) % 2]]
                evidence.append(dict(first_action=r["action"], observed_response=r.get("response", "unobserved")))
            pair = {a: trials[day, partner, a] for a in ACTIONS}
            complete = all(r["success"] for r in pair.values())
            best = min(r["completion_steps"] for r in pair.values()) if complete else None
            initial = next((r["initial"] for r in pair.values() if "initial" in r), None)
            if initial is None:
                raise ValueError(f"Missing initial scene for day {day}")
            for count in (0, 1, 3):
                obs = dict(dishes=initial, previous_days=evidence[:count])
                choice = decide(obs, PROMPT, ACTIONS)
                chosen = pair[choice]
                steps = chosen.get("completion_steps") if chosen["success"] else None
                result = dict(day=day, partner=partner, history_days=count, observation=obs,
                              choice=choice, success=chosen["success"], error=chosen.get("error"),
                              completion_steps=steps, regret_steps=steps-best if complete else None)
                out.write(json.dumps(result) + "\n")
                out.flush()
                decisions.append(result)
    report = {}
    for count in (0, 1, 3):
        group = [r for r in decisions if r["history_days"] == count]
        matched = [r for r in group if r["regret_steps"] is not None]
        report[count] = dict(choices=len(group), successful=sum(r["success"] for r in group),
                             complete_pairs=len(matched),
                             fastest_choices=sum(r["regret_steps"] == 0 for r in matched),
                             mean_completion_steps=mean(r["completion_steps"] for r in matched) if matched else None,
                             mean_regret_steps=mean(r["regret_steps"] for r in matched) if matched else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for p in PARTNERS
            for line in (args.source / f"{p}.jsonl").read_text().splitlines()]
    with (args.output / "decisions.jsonl").open("x") as out:
        report = evaluate(rows, choose_qwen, out)
    summary = dict(model=os.getenv("QWEN_MODEL", MODEL), forced_run=str(args.source.resolve()),
                   seed=rows[0]["seed"], history_conditions=report)
    content = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
