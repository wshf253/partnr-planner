"""Compare recorded and counterfactual Qwen prompts on identical table observations."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean

from .cleanup_allocation import ACTIONS, BATCH_PROMPT, CONDITIONS, PARALLEL, PARTNERS
from .qwen import MODEL, choose_qwen

GUIDANCE = (
    "Use the past encounters to predict what the person is likely to do after each "
    "of your two possible actions. Consider who would then do the washing, which "
    "jobs could proceed at the same time, and which jobs would have to wait before "
    "you choose."
)
NEW_PROMPT = BATCH_PROMPT + "\n" + GUIDANCE


def load_cases(paths):
    cases = defaultdict(lambda: {"forced": {}, "evaluation": {}})
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["protocol"] != PARALLEL or r["backend"] != "habitat" or not r["success"]:
                raise ValueError(f"Expected completed parallel Habitat run in {path}")
            if r["phase"] == "experience":
                continue
            key = r["seed"], r["day"], r["partner"]
            group = cases[key][r["phase"]]
            if r["condition"] in group:
                raise ValueError(f"Duplicate {key} {r['condition']}")
            group[r["condition"]] = r
    for key, case in cases.items():
        if set(case["forced"]) != set(ACTIONS) or set(case["evaluation"]) != set(CONDITIONS):
            raise ValueError(f"Incomplete costs or historical Qwen decisions for {key}")
        start = case["forced"][ACTIONS[0]]["start"]
        if any(r["start"] != start for group in case.values() for r in group.values()):
            raise ValueError(f"Unmatched geometry for {key}")
        for r in case["evaluation"].values():
            if r["model"] != os.environ.get("QWEN_MODEL", MODEL):
                raise ValueError("Use the same served model as the logged decisions")
    if not cases:
        raise ValueError("No evaluation cases found")
    return cases


def summarize(rows):
    result = {}
    for partner in ("all", *PARTNERS):
        group = [r for r in rows if partner == "all" or r["partner"] == partner]
        if not group:
            continue
        stats = {}
        for variant in ("original", "guided"):
            means = {}
            for condition in CONDITIONS:
                subset = [r for r in group if r["condition"] == condition]
                values = [r[variant] for r in subset]
                means[condition] = mean(v["steps"] for v in values)
                stats.setdefault(variant, {})[condition] = dict(
                    n=len(values), fastest=sum(v["steps"] == min(r["costs"].values())
                                                for r, v in zip(subset, values)),
                    actions=dict(Counter(v["action"] for v in values)),
                    mean_steps=means[condition])
            for condition in ("none", "swapped"):
                stats[variant]["own_vs_" + condition] = means[condition] - means["own"]
        stats["change_in_own_vs_swapped"] = stats["guided"]["own_vs_swapped"] - stats["original"]["own_vs_swapped"]
        stats["changed_choices"] = sum(r["original"]["action"] != r["guided"]["action"] for r in group)
        result[partner] = stats
    return result


def run(paths, output):
    cases = load_cases(paths)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output/"decisions.jsonl").open("x") as log:
        for (seed, day, partner), case in sorted(cases.items()):
            costs = {a:r["completion_steps"] for a,r in case["forced"].items()}
            for condition in CONDITIONS:
                old = case["evaluation"][condition]
                obs = old["observation"]
                action = choose_qwen(obs, NEW_PROMPT, ACTIONS)
                row = dict(seed=seed, day=day, partner=partner, condition=condition, observation=obs,
                           costs=costs, original=dict(action=old["action"], steps=costs[old["action"]]),
                           guided=dict(action=action, steps=costs[action]))
                log.write(json.dumps(row)+"\n")
                log.flush()
                rows.append(row)
    report = dict(model=os.getenv("QWEN_MODEL", MODEL), original_prompt=BATCH_PROMPT,
                  guided_prompt=NEW_PROMPT, cases=len(cases), results=summarize(rows))
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = [f for p in args.paths for f in (sorted(p.glob("seed-*/episodes.jsonl")) if p.is_dir() else [p])]
    run(paths, args.output)
