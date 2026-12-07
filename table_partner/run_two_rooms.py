"""Matched two-room partner-transfer experiments. All physical costs come from rollouts."""

import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
from statistics import mean

from .native import HabitatSession, generate
from .qwen import choose_qwen
from .routines import World
from .run_dialog import starting_state
from .two_rooms import TwoRooms, delivery, search, rng_for, KITCHEN, DINING, SIDE

PROFILES = {"delivery": ("area", "relay"), "search": ("reporter", "selective")}
ACTIONS = {
    "delivery": ("carry", "elsewhere", "ask"),
    "search": ("check", "elsewhere", "ask"),
}
# Paraphrased common principles from LLawCo_partnr/llm_align/prompt/principles.json.
GENERAL = (
    "Coordinate possession, check prerequisites, and replan when observations conflict."
)
BUDGET = 6
CONDITIONS = (
    "fresh",
    "first_question",
    "matched_raw",
    "swapped_raw",
    "generic",
    "fixed_rule",
    "frozen_rule",
    "updated_rule",
    "new_fresh",
    "new_partner",
    "oracle",
)


def observation_record(scenario, decision):
    v = decision["view"]
    if scenario == "delivery":
        evidence = {"I will finish it.": "deliver", "Please take it.": "source"}.get(
            decision["reply"]
        )
        if evidence is None and decision["choice"] == "carry":
            evidence = "deliver" if decision["observed_return"] else "source"
        return dict(
            context="batch" if v["remaining"] > 1 else "single",
            route_m=v["route_m"],
            opening=decision["choice"],
            result=decision["outcome"],
            evidence=evidence,
        )
    seen = decision["seen_on_human_visit"]
    return dict(
        context="blocking" if v["blocking"] else "incidental",
        opening=decision["choice"],
        reported=bool(v["report"]),
        seen=seen,
        evidence=("reported" if v["report"] else "silent") if seen else None,
    )


def rules(records):
    grouped = {}
    for e in records:
        if e["evidence"] is not None:
            key = e["context"]
            group = grouped.setdefault(key, dict(counts={}))
            label = e["evidence"]
            group["counts"][label] = group["counts"].get(label, 0) + 1
            group["latest"] = label
    return grouped


def memory(condition, own, other):
    if condition in ("fresh", "first_question", "new_fresh", "oracle"):
        return {}
    if condition in ("matched_raw", "swapped_raw", "new_partner"):
        return dict(encounters=(other if condition == "swapped_raw" else own)[-BUDGET:])
    if condition == "generic":
        mixed = [
            e
            for pair in zip(own, other)
            for e in sorted(pair, key=lambda rec: json.dumps(rec, sort_keys=True))
        ]
        return dict(principle=GENERAL, patterns=rules(mixed[-BUDGET:]))
    return dict(patterns=rules(own[:2] if condition == "fixed_rule" else own[-BUDGET:]))


def choose(policy, scenario, view, choices, knowledge):
    if policy == "qwen":
        instruction = (
            "Choose the next action to finish both rooms with few trips and little waiting. "
            "carry delivers the staged item; elsewhere handles the parallel job. "
            "In search, check inspects the person's room; elsewhere inspects the other room. "
            "Silence leaves presence uncertain. ask obtains a truthful reply at the next planning "
            "boundary. After an empty search continue checks the remaining room, finish skips the item. "
            "If a reply arrives, follow_plan accepts it or explicitly reallocate with take_delivery or take_other. "
            "Return exactly one JSON object with decision equal to an available action."
        )
        return choose_qwen(
            dict(scenario=scenario, view=view, memory=knowledge, actions=choices),
            instruction,
            choices,
        )
    if "follow_plan" in choices:
        return "follow_plan"
    if "continue" in choices:
        return "continue"
    if "oracle" in knowledge:
        profile = knowledge["oracle"]
        if scenario == "search":
            return (
                "check"
                if view["report"]
                else ("elsewhere" if profile == "reporter" else "ask")
            )
        return "carry" if profile == "relay" and view["remaining"] > 1 else "elsewhere"
    return "ask"


def evaluation_order(args):
    scenario, seed = args.scenario, args.seed
    order = [3, 4] if seed % 2 else [4, 3]
    if args.calibration:
        if args.forced_only:
            raise ValueError("Calibration screening applies to transfer runs")
        calibration = json.loads(args.calibration.read_text())
        entries = [e for e in calibration["stability"] if e["scenario"] == scenario]
        if not entries or calibration.get("backend") != args.backend:
            raise ValueError("Calibration must cover this scenario and backend")
        if any(seed in e["seeds"] for e in entries):
            raise ValueError("Select a transfer seed held out from this calibration")
        order = [
            index
            for index in order
            if any(e["day"] == index + 1 and e["passes_calibration"] for e in entries)
        ]
        if not order:
            raise ValueError(
                f"No {scenario} task family passed calibration in {args.calibration}; no transfer episodes scheduled"
            )
    return order


def run(args):
    scenario, seed = args.scenario, args.seed
    order = evaluation_order(args)
    profiles = PROFILES[scenario]
    routine = TwoRooms(scenario)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset or args.output / "episodes.json.gz"
    rows, starts, views = [], {}, {}
    histories = {p: [] for p in profiles}
    with (args.output / "episodes.jsonl").open("x") as log:
        if args.backend == "habitat" and not args.dataset:
            generate(dataset, 5, seed, routine.day, routine)

        def trial(index, profile, phase, condition, own=(), other=(), first=None):
            row = dict(
                seed=seed,
                scenario=scenario,
                backend=args.backend,
                day=index + 1,
                partner=profile,
                phase=phase,
                condition=condition,
                decisions=[],
                messages=[],
                timeout=False,
                model=(
                    os.environ.get("QWEN_MODEL", "qwen3.8-27B")
                    if args.policy == "qwen" and not first
                    else None
                ),
                individual=f"{profile}-"
                + ("new" if condition in ("new_fresh", "new_partner") else "familiar"),
                policy=args.policy,
            )
            world = None
            try:
                session = (
                    closing(HabitatSession(dataset, seed))
                    if args.backend == "habitat"
                    else nullcontext()
                )
                with session as native:
                    if native:
                        meta = native.episodes[index].info["table_partner"]
                        if (
                            meta["protocol"] != routine.name
                            or meta["layout"]["seed"] != seed
                        ):
                            raise ValueError("Scenario or layout seed mismatch")
                        spec = native.start(index)
                        layout = meta["layout"]
                    else:
                        spec = routine.day(index, seed)
                        layout = dict(
                            route_m=2 if index in (0, 3) else 9, scene="symbolic"
                        )
                    row["layout"] = layout
                    row["route_m"] = round(layout["route_m"], 2)
                    world = World(spec, routine, native)
                    if not native:
                        world.places.update(
                            {KITCHEN: 0, DINING: row["route_m"], SIDE: -6}
                        )
                        position_rng = rng_for(
                            seed, index, "symbolic starting positions"
                        )
                        world.positions = {
                            a: position_rng.randint(-5, 5) for a in (0, 1)
                        }
                    state = starting_state(world)
                    row["initial"] = state
                    if starts.setdefault(index, state) != state:
                        raise RuntimeError("Unmatched starting geometry")

                    def decision(view, choices):
                        prior = list(own)
                        if condition == "updated_rule":
                            prior.extend(
                                observation_record(scenario, d)
                                for d in row["decisions"]
                            )
                        info = memory(condition, prior, other)
                        if condition == "oracle":
                            info["oracle"] = profile
                            info["policy"] = (
                                "Area delivers; relay sources on the distant one-item experience and distant batches. "
                                "On the first transfer decision the chance of sourcing is 0.3 for area or 0.7 for relay."
                                if scenario == "delivery"
                                else "Both always report blockers. For incidental sightings, reporter reports with probability 0.8 and selective 0.2."
                            )
                        # Uniform maximum serialized memory budget; no hidden profile in other prompts.
                        if len(json.dumps(info)) > 2048:
                            raise ValueError("Partner memory exceeds common budget")
                        view = dict(
                            view,
                            goal=routine.instruction_for(spec),
                            earlier_this_episode=[
                                observation_record(scenario, d)
                                for d in row["decisions"]
                            ][-BUDGET:],
                        )
                        row.setdefault("planner_inputs", []).append(
                            dict(view=view, memory=info, actions=choices)
                        )
                        planner = "reference" if first is not None else args.policy
                        return choose(planner, scenario, view, choices, info)

                    fn = delivery if scenario == "delivery" else search
                    instance_seed = (
                        seed + 100000
                        if condition in ("new_fresh", "new_partner")
                        else seed
                    )
                    opening = "ask" if condition == "first_question" else first
                    row.update(fn(world, row, decision, opening, instance_seed))
                    # Search reports are a treatment outcome. Match its pre-report local state instead.
                    view = dict(row["first_view"])
                    view.pop("report", None)
                    if (
                        "decision_state" in row
                        and starts.setdefault(
                            ("decision", index), row["decision_state"]
                        )
                        != row["decision_state"]
                    ):
                        raise ValueError("Unmatched geometry at first allocation")
                    if views.setdefault(index, view) != view:
                        raise ValueError("Unmatched decision context")
                    row["missed_objects"] = sum(
                        d.location != routine.target(d) for d in spec.dishes
                    )
            except Exception as exc:
                row.update(success=False, error=str(exc))
                msg = str(exc).lower()
                row["timeout"] = any(
                    t in msg
                    for t in ("skill budget", "timeout", "timed out", "episode ended")
                )
            if world:
                row["steps"] = world.native.steps if world.native else world.steps
                row["idle_steps"] = (
                    {a: row["steps"] - world.busy[a] for a in (0, 1)}
                    if "error" not in row
                    else None
                )
            row["duplicate_trips"] = sum(d["duplicate_trips"] for d in row["decisions"])
            row["human_turns"] = sum(e["source"] == 1 for e in row["messages"])
            row["message_words"] = sum(
                len(e["content"].split()) for e in row["messages"]
            )
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            return row

        if not args.forced_only:
            for index in (0, 1, 2):
                for p in profiles:
                    r = trial(index, p, "experience", "matched_raw", histories[p])
                    if not r["success"] and ("error" in r or not r["decisions"]):
                        raise RuntimeError(f"Experience failed; inspect {log.name}")
                    histories[p].extend(
                        observation_record(scenario, d) for d in r["decisions"]
                    )
            (args.output / "partner_records.json").write_text(
                json.dumps(histories, indent=2) + "\n"
            )

        for slot in range(len(order)):
            for j, p in enumerate(profiles):
                index = order[slot] if j == 0 else order[-1 - slot]
                for a in ACTIONS[scenario]:
                    trial(index, p, "evaluation", "forced_" + a, first=a)
                if not args.forced_only:
                    for c in CONDITIONS:
                        trial(
                            index,
                            p,
                            "evaluation",
                            c,
                            histories[p],
                            histories[profiles[1 - j]],
                        )
    summary = aggregate(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if any("error" in r for r in rows):
        raise SystemExit("Rollout errors recorded; inspect episodes.jsonl")


def aggregate(rows):
    groups = {}
    for r in rows:
        if r["phase"] == "evaluation":
            groups.setdefault((r["scenario"], r["seed"], r["day"], r["partner"]), {})[
                r["condition"]
            ] = r
    conditions = {}
    for scenario in {key[0] for key in groups}:
        cases = [g for key, g in groups.items() if key[0] == scenario]
        labels = set.union(*(set(g) for g in cases))
        conditions[scenario] = {}
        for label in sorted(labels):
            all_rows = [g[label] for g in cases if label in g]
            paired = [
                g[label]
                for g in cases
                if labels <= g.keys() and all(r["success"] for r in g.values())
            ]
            conditions[scenario][label] = dict(
                n=len(all_rows),
                success=sum(r["success"] for r in all_rows),
                timeouts=sum(r["timeout"] for r in all_rows),
                paired_n=len(paired),
                paired_steps=mean(r["steps"] for r in paired) if paired else None,
            )
    checks = []
    for scenario, seed, day in sorted({k[:3] for k in groups}):
        winners = {}
        for p in PROFILES[scenario]:
            g = groups.get((scenario, seed, day, p), {})
            forced = {a: g.get("forced_" + a, {}) for a in ACTIONS[scenario]}
            if all(r.get("success") for r in forced.values()):
                best = min(r["steps"] for r in forced.values())
                winners[p] = [a for a, r in forced.items() if r["steps"] == best]
        checks.append(
            dict(
                scenario=scenario,
                seed=seed,
                day=day,
                winners=winners,
                crossover=(
                    not set.intersection(*(set(w) for w in winners.values()))
                    if len(winners) == 2
                    else None
                ),
            )
        )
    # Use the available pairs for each comparison. Count failures separately
    # so that a fast but incomplete search cannot look like a better team.
    for scenario, labels in conditions.items():
        cases = [g for key, g in groups.items() if key[0] == scenario]
        for label, stats in labels.items():
            selected = [g[label] for g in cases if label in g]
            finished = [r for r in selected if "missed_objects" in r]
            stats.update(
                scored=len(finished),
                errors=sum("error" in r for r in selected),
                total_missed=sum(r["missed_objects"] for r in finished),
            )
            for field in ("steps", "human_turns", "message_words", "duplicate_trips"):
                values = [r[field] for r in selected if field in r]
                stats["mean_" + field] = mean(values) if values else None
            idle = [r["idle_steps"] for r in finished if r["idle_steps"] is not None]
            stats["mean_idle_by_agent"] = (
                {str(a): mean(s.get(a, s.get(str(a))) for s in idle) for a in (0, 1)}
                if idle
                else None
            )
            pairs = [
                g
                for g in cases
                if all(g.get(k, {}).get("success") for k in (label, "fresh"))
            ]
            stats["pairs_vs_fresh"] = len(pairs)
            stats["paired_delta_vs_fresh"] = (
                mean(g[label]["steps"] - g["fresh"]["steps"] for g in pairs)
                if pairs
                else None
            )
    by_case = []
    for (scenario, seed, day, partner), group in groups.items():
        for left, right in (
            ("matched_raw", "fresh"),
            ("matched_raw", "swapped_raw"),
            ("matched_raw", "first_question"),
            ("oracle", "first_question"),
            ("updated_rule", "fixed_rule"),
            ("updated_rule", "frozen_rule"),
            ("updated_rule", "generic"),
            ("new_partner", "new_fresh"),
        ):
            if left not in group or right not in group:
                continue
            a, b = group[left], group[right]
            ok = a["success"] and b["success"]
            by_case.append(
                dict(
                    scenario=scenario,
                    seed=seed,
                    day=day,
                    partner=partner,
                    comparison=[left, right],
                    success=[a["success"], b["success"]],
                    steps_saved=b["steps"] - a["steps"] if ok else None,
                    human_turns_saved=(
                        b["human_turns"] - a["human_turns"] if ok else None
                    ),
                )
            )
    return dict(conditions=conditions, forced_checks=checks, paired_comparisons=by_case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=PROFILES, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-calibration", action="store_true")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--calibration",
        type=Path,
        help="screen held-out transfer with a multi-seed summary",
    )
    parser.add_argument("--backend", choices=("habitat", "symbolic"), default="habitat")
    parser.add_argument("--policy", choices=("reference", "qwen"), default="qwen")
    parser.add_argument("--forced-only", action="store_true")
    args = parser.parse_args()
    if args.check_calibration:
        try:
            evaluation_order(args)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"{exc}\n")
    elif args.output is None:
        parser.error("--output is required for a run")
    else:
        run(args)
