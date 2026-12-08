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


def load_cases(paths, experience=None):
    cases = defaultdict(lambda: {"forced": {}, "evaluation": {}})
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["protocol"] != PARALLEL or r["backend"] != "habitat" or not r["success"]:
                raise ValueError(f"Expected completed parallel Habitat run in {path}")
            if r["phase"] == "experience":
                if experience is not None:
                    encounters = experience[r["seed"], r["partner"]]
                    if r["day"] in encounters:
                        raise ValueError(f"Duplicate experience day in {path}")
                    encounters[r["day"]] = r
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


def with_feedback(obs, condition, partner, seed, day, experience):
    if condition == "none":
        if obs["history"]:
            raise ValueError("Unexpected history in the no-history condition")
        return obs
    source = partner if condition == "own" else next(p for p in PARTNERS if p != partner)
    encounters = sorted(experience[seed, source].items())
    if len(encounters) != 4 or len(obs["history"]) != 4:
        raise ValueError("Expected four earlier experience days")
    history = []
    for record, (past_day, past) in zip(obs["history"], encounters):
        expected = dict(table=past["observation"]["table"], first=past["action"], sightings=past["sightings"])
        if record != expected or past_day >= day:
            raise ValueError("History does not match this condition's past encounters")
        history.append(dict(record, completion_steps=past["completion_steps"]))
    return dict(obs, history=history)


def summarize(rows, variants=("original", "guided")):
    result = {}
    for partner in ("all", *PARTNERS):
        group = [r for r in rows if partner == "all" or r["partner"] == partner]
        if not group:
            continue
        stats = {}
        for variant in variants:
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
        before, after = variants
        stats["change_in_own_vs_swapped"] = stats[after]["own_vs_swapped"] - stats[before]["own_vs_swapped"]
        stats["changed_choices"] = sum(r[before]["action"] != r[after]["action"] for r in group)
        stats["changes_by_condition"] = {}
        for c in CONDITIONS:
            gains = [r[before]["steps"] - r[after]["steps"] for r in group
                     if r["condition"] == c and r[before]["action"] != r[after]["action"]]
            stats["changes_by_condition"][c] = dict(changed=len(gains), faster=sum(v > 0 for v in gains),
                                                    slower=sum(v < 0 for v in gains), total_steps_saved=sum(gains))
        result[partner] = stats
    return result


def run(paths, output, feedback=False):
    experience = defaultdict(dict)
    cases = load_cases(paths, experience if feedback else None)
    variants = ("guided", "guided_feedback") if feedback else ("original", "guided")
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
                if feedback:
                    enriched = with_feedback(obs, condition, partner, seed, day, experience)
                    choice = action if condition == "none" else choose_qwen(enriched, NEW_PROMPT, ACTIONS)
                    row["feedback_observation"] = enriched
                    row["guided_feedback"] = dict(action=choice, steps=costs[choice])
                log.write(json.dumps(row)+"\n")
                log.flush()
                rows.append(row)
    report = dict(model=os.getenv("QWEN_MODEL", MODEL), original_prompt=BATCH_PROMPT,
                  guided_prompt=NEW_PROMPT, cases=len(cases), compared_variants=variants, results=summarize(rows, variants))
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feedback", action="store_true")
    args = parser.parse_args()
    paths = [f for p in args.paths for f in (sorted(p.glob("seed-*/episodes.jsonl")) if p.is_dir() else [p])]
    run(paths, args.output, args.feedback)
