"""Run matched forced and policy openings with measurable reply latency."""
import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
from statistics import mean

from .ask_or_act import OPENINGS, WaitRoutine, rollout
from .dialog import FAMILIES, PARTNERS
from .native import HabitatSession, generate
from .qwen import MODEL
from .routines import World


def summarize(rows):
    groups = {}
    for r in rows:
        if r["phase"] == "evaluation":
            groups.setdefault((r["day"], r["workload"], r["partner"]), {})[r["condition"]] = r
    matched = [g for g in groups.values() if all(r["success"] for r in g.values())]
    conditions = {}
    for label in next(iter(groups.values())):
        all_rows = [g[label] for g in groups.values()]
        valid = [g[label] for g in matched]
        conditions[label] = dict(
            n=len(all_rows), successes=sum(r["success"] for r in all_rows), paired_n=len(valid),
            mean_steps=mean(r["steps"] for r in valid) if valid else None,
            ask_rate=mean(int(r["asked"]) for r in valid) if valid else None,
            mean_wait_steps=mean(r["wait_steps"] for r in valid) if valid else None,
            mean_regret_steps=mean(g[label]["steps"] - min(g[f"forced_{a}"]["steps"] for a in OPENINGS)
                                   for g in matched) if matched else None)
    costs = []
    for (day, workload, partner), g in groups.items():
        steps = {a: g[f"forced_{a}"]["steps"] if g[f"forced_{a}"]["success"] else None for a in OPENINGS}
        costs.append(dict(day=day, workload=workload, partner=partner, steps=steps))
    return dict(conditions=conditions, forced_costs=costs)


def run(args):
    routine = WaitRoutine()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    starts = {}
    memories = {p: [] for p in PARTNERS}
    dataset = args.dataset or args.output / "episodes.json.gz"
    with (args.output / "episodes.jsonl").open("x") as out:
        if args.backend == "habitat" and not args.dataset:
            generate(dataset, len(FAMILIES), args.seed, routine.day, routine)

        def trial(day, workload, partner, phase, condition, history, forced=None):
            row = dict(day=day+1, workload=workload, partner=partner, phase=phase,
                       condition=condition, seed=args.seed, backend=args.backend,
                       policy="forced" if forced else args.policy)
            try:
                session = closing(HabitatSession(dataset, args.seed)) if args.backend == "habitat" else nullcontext()
                with session as native:
                    if native and native.episodes[day].info["table_partner"].get("protocol") != routine.name:
                        raise ValueError("Expected an ask_or_act dataset containing the preparation plate")
                    spec = native.start(day) if native else routine.day(day, args.seed)
                    world = World(spec, routine, native)
                    rollout(world, partner, workload, history, args.policy, forced, row)
                    if starts.setdefault((day, workload), row["initial"]) != row["initial"]:
                        raise ValueError("Unmatched decision state")
            except Exception as exc:
                row.update(success=False, error=str(exc))
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            return row

        if not args.forced_only:
            for day in range(3):
                for partner in PARTNERS:
                    # Identical probe schedule and past robot actions across partners.
                    r = trial(day, "short" if day % 2 == 0 else "long", partner,
                              "experience", "probe", [], "ask")
                    if not r["success"]:
                        raise RuntimeError(f"Experience failed: {r.get('error', 'goal not reached')}")
                    memories[partner].append(r["record"])
        for day in range(3, len(FAMILIES)):
            for workload in ("short", "long"):
                for i, partner in enumerate(PARTNERS):
                    for action in OPENINGS:
                        trial(day, workload, partner, "evaluation", f"forced_{action}", [], action)
                    if args.forced_only:
                        continue
                    trial(day, workload, partner, "evaluation", "none", [])
                    for count in (1, 3):
                        for label, source in (("own", partner), ("swapped", PARTNERS[1-i])):
                            trial(day, workload, partner, "evaluation", f"{label}_{count}", memories[source][:count])
    result = summarize(rows)
    result.update(seed=args.seed, backend=args.backend, policy=args.policy,
                  model=os.getenv("QWEN_MODEL", MODEL) if args.policy == "qwen" and not args.forced_only else None)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["conditions"], indent=2))
    if any(not r["success"] for r in rows):
        raise SystemExit("Failed trials; inspect episodes.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("symbolic", "habitat"), default="habitat")
    parser.add_argument("--policy", choices=("reference", "qwen"), default="qwen")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forced-only", action="store_true")
    run(parser.parse_args())
