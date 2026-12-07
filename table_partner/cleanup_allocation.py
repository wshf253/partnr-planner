"""Matched first allocations after four observable dish-cleanup encounters."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from statistics import mean

from .native import HabitatSession, generate
from .qwen import MODEL, choose_qwen
from .robot_first import ACTIONS, PARTNERS, RobotFirst
from .routines import World
from .run_dialog import starting_state
from .scenario import DINING, KITCHEN, Dish

CONDITIONS = ("none", "own", "swapped")
PROMPT = """You and another person clear the dishes after meals. They start at the
kitchen sink washing a cup. You start at the dining table. Choose your first
job to minimize the time until all dishes are put away and cups are clean.
stage_cup brings the dirty table cup to the sink for the person to wash.
collect_plate puts a table plate away yourself. Only the person can wash.
History records your past first job and what you saw them carrying afterwards.
An empty sightings list means you did not observe what they carried.
Reply with one JSON object with decision equal to stage_cup or collect_plate."""


class Cleanup(RobotFirst):
    def __init__(self):
        super().__init__()
        self.name = "cleanup_allocation"

    def day(self, index, seed):
        day = super().day(index, seed)
        day.dishes.append(Dish("current_cup", "cup", KITCHEN, False))
        return day


def observe_carry(native, sightings):
    sim = native.env.sim
    human = sim.agents_mgr[1]
    if not human.grasp_mgr.is_grasped:
        return
    robot_pos, human_pos = [sim.agents_mgr[i].articulated_agent.base_pos for i in (0, 1)]
    if math.dist(robot_pos, human_pos) > 3 or not any(
        r.contains(robot_pos) and r.contains(human_pos) for r in sim.semantic_scene.regions
    ):
        return
    handle = sim.get_rigid_object_manager().get_object_handle_by_id(human.grasp_mgr.snap_idx)
    for name in ("plate", "cup"):
        if handle == native.objects[name] and name not in sightings:
            sightings.append(name)


def setup(world):
    world.perform({0: [("Navigate", "cup", None)],
                   1: [("Rearrange", "current_cup", "faucet"), ("Navigate", "current_cup", None)]})
    return dict(visible_plates=sum(d.kind == "plate" and d.location == DINING for d in world.day.dishes),
                dirty_table_cups=1)


def finish(world, partner, action, sightings):
    start = world.steps
    opening = ("cup", "faucet") if action == "stage_cup" else ("plate", KITCHEN)
    world.perform({0: [("Rearrange", *opening)],
                   1: [("Clean", "current_cup", None), ("Rearrange", "current_cup", KITCHEN)]})
    if world.native:
        world.native.step_observer = lambda: observe_carry(world.native, sightings)
    robot = world.move(0, "second_plate")
    human = world.move(1, "cup") if action == "collect_plate" else [
        ("Navigate", "cup", None), ("Clean", "cup", None), ("Rearrange", "cup", KITCHEN)]
    if action == "stage_cup":
        if partner == "keep_washing":
            robot = world.move(0, "plate") + robot
        else:
            human = world.move(1, "plate") + human
    world.perform({0: robot, 1: human})
    return dict(world.result(), completion_steps=world.steps-start)


def read_rows(directory):
    return [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]


def avg(values):
    values = list(values)
    return mean(values) if values else None


def summarize(rows):
    forced = {}
    evaluations = {}
    for r in rows:
        key = (r["seed"], r["day"], r["partner"])
        if r["phase"] == "forced":
            forced.setdefault(key, {})[r["condition"]] = r
        elif r["phase"] == "evaluation":
            evaluations.setdefault(key, {})[r["condition"]] = r
    layouts = []
    winners = {}
    for seed, day in sorted({k[:2] for k in forced}):
        costs = {}
        for partner in PARTNERS:
            entries = forced.get((seed, day, partner), {})
            costs[partner] = {a: entries[a]["completion_steps"] for a in ACTIONS
                              if a in entries and entries[a]["success"]}
            if len(costs[partner]) == 2:
                best = min(costs[partner].values())
                winners[seed, day, partner] = [a for a in ACTIONS if costs[partner][a] == best]
        item = dict(seed=seed, day=day, costs=costs, value_steps=None)
        if all(len(c) == 2 for c in costs.values()):
            common = min(mean(c[a] for c in costs.values()) for a in ACTIONS)
            personalized = mean(min(c.values()) for c in costs.values())
            item.update(common_steps=common, personalized_steps=personalized,
                        value_steps=common-personalized)
        layouts.append(item)
    summary = dict(layouts=layouts, complete_layouts=sum(x["value_steps"] is not None for x in layouts),
                   mean_partner_value_steps=avg(x["value_steps"] for x in layouts if x["value_steps"] is not None),
                   failed_trials=sum(not r["success"] for r in rows))
    for partner in ("all", *PARTNERS):
        groups = {k:g for k,g in evaluations.items() if partner == "all" or k[2] == partner}
        if not groups:
            continue
        stats = {}
        for c in CONDITIONS:
            selected = [(k,g[c]) for k,g in groups.items() if c in g]
            scored = [(r["action"], winners[k]) for k,r in selected if "action" in r and k in winners]
            decisive = [(a,w) for a,w in scored if len(w)==1]
            stats[c] = dict(n=len(selected), successes=sum(r["success"] for _,r in selected),
                            decisive=len(decisive), fastest=sum(a in w for a,w in decisive),
                            ties=len(scored)-len(decisive))
        for c in ("none", "swapped"):
            savings = [g[c]["completion_steps"]-g["own"]["completion_steps"] for g in groups.values()
                       if all(g.get(j, {}).get("success") for j in (c, "own"))]
            stats["own_vs_"+c] = dict(pairs=len(savings), mean_steps_saved=avg(savings))
        summary[partner] = stats
    return summary


def execute_trial(row, dataset, memory, first, expected_start):
    routine = Cleanup()
    i = row["day"] - 1
    partner = row["partner"]
    try:
        session = closing(HabitatSession(Path(dataset), row["seed"])) if row["backend"] == "habitat" else nullcontext()
        with session as native:
            if native and native.episodes[i].info["table_partner"]["protocol"] != routine.name:
                raise ValueError("Wrong dataset protocol")
            day = native.start(i) if native else routine.day(i, row["seed"])
            if asdict(day) != asdict(routine.day(i, row["seed"])):
                raise ValueError("Unexpected day specification")
            world = World(day, routine, native)
            view = setup(world)
            state = starting_state(world)
            if expected_start is not None and expected_start != state:
                raise RuntimeError("Unmatched poses at decision")
            row["start"] = state
            obs = dict(table=view, history=list(memory))
            row["observation"] = obs
            if first is None:
                row["model"] = os.getenv("QWEN_MODEL", MODEL)
                first = choose_qwen(obs, PROMPT, ACTIONS)
            row["action"] = first
            row["sightings"] = []
            try:
                row.update(finish(world, partner, first, row["sightings"]))
            finally:
                if native:
                    native.step_observer = None
    except Exception as exc:
        row.update(success=False, error=str(exc))
    return row


def isolated_trial(request):
    # Keep native logs on the worker's stderr/stdout and exchange only JSON via file.
    with TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        child = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-m", "table_partner.cleanup_allocation",
             "--worker-result", str(result)], input=json.dumps(request), text=True)
        if child.returncode:
            raise RuntimeError(f"Rollout child exited with status {child.returncode}")
        return json.loads(result.read_text())


def run(args):
    routine = Cleanup()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows, starts = [], {}
    histories = {p: [] for p in PARTNERS}
    schedule = list(ACTIONS)*2
    random.Random(f"experience/{args.seed}").shuffle(schedule)
    source = args.forced_run / f"seed-{args.seed}" if args.forced_run else out
    dataset = source / "episodes.json.gz"
    if args.forced_run:
        rows = read_rows(source)
        expected = {(d,p,a) for d in range(5,9) for p in PARTNERS for a in ACTIONS}
        keys = {(r["day"], r["partner"], r["condition"]) for r in rows}
        if keys != expected or len(rows) != len(keys) or any(
            r["phase"] != "forced" or r["seed"] != args.seed or r["backend"] != args.backend for r in rows
        ):
            raise ValueError("Expected matching forced cleanup rows for all four evaluation days")
        for r in rows:
            if "start" in r and starts.setdefault(r["day"], r["start"]) != r["start"]:
                raise ValueError("Inconsistent forced starting geometry")

    with (out/"episodes.jsonl").open("x") as log:
        for r in rows:
            log.write(json.dumps(r)+"\n")
        if args.backend == "habitat" and args.forced_only:
            print(f"Generating seed={args.seed} dataset={dataset}", flush=True)
            subprocess.run([sys.executable, "-X", "faulthandler", "-m",
                            "table_partner.cleanup_allocation", "--generate-dataset",
                            str(dataset), "--seed", str(args.seed)], check=True)

        def trial(i, partner, phase, condition, memory, first=None):
            row = dict(seed=args.seed, day=i+1, partner=partner, phase=phase, condition=condition,
                       backend=args.backend, success=False)
            request = dict(row=row, dataset=str(dataset), memory=memory, first=first,
                           expected_start=starts.get(i+1))
            child_error = None
            if args.backend == "habitat":
                print(f"Rollout seed={args.seed} day={i+1} partner={partner} condition={condition}", flush=True)
                try:
                    row = isolated_trial(request)
                except RuntimeError as exc:
                    child_error = exc
                    row.update(success=False, error=str(exc))
            else:
                row = execute_trial(**request)
            if "start" in row:
                starts.setdefault(i+1, row["start"])
            rows.append(row)
            log.write(json.dumps(row)+"\n")
            log.flush()
            if child_error:
                raise child_error
            return row

        if not args.forced_only:
            for i, first in enumerate(schedule):
                for partner in PARTNERS:
                    row = trial(i, partner, "experience", first, [], first)
                    if not row["success"]:
                        raise RuntimeError(f"Experience failed on day {i+1}: {row.get('error', 'goal unmet')}")
                    histories[partner].append(dict(table=row["observation"]["table"], first=first,
                                                   sightings=row["sightings"]))
        for i in range(4, 8):
            for j, partner in enumerate(PARTNERS):
                if args.forced_only:
                    for action in ACTIONS:
                        trial(i, partner, "forced", action, [], action)
                else:
                    for c in CONDITIONS:
                        memory = {"none": [], "own": histories[partner], "swapped": histories[PARTNERS[1-j]]}[c]
                        trial(i, partner, "evaluation", c, memory)
    (out/"summary.json").write_text(json.dumps(summarize(rows), indent=2)+"\n")
    if any(not r["success"] for r in rows):
        raise SystemExit("Failed trials recorded in episodes.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--backend", choices=("habitat", "symbolic"), default="habitat")
    p.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--generate-dataset", type=Path, help=argparse.SUPPRESS)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--forced-only", action="store_true")
    group.add_argument("--forced-run", type=Path)
    args = p.parse_args()
    if args.worker_result:
        row = execute_trial(**json.load(sys.stdin))
        args.worker_result.write_text(json.dumps(row))
    elif args.generate_dataset:
        routine = Cleanup()
        generate(args.generate_dataset, 8, args.seed, routine.day, routine)
    elif args.runs:
        print(json.dumps(summarize([r for path in args.runs for r in read_rows(path)]), indent=2))
    elif args.output and (args.forced_only or args.forced_run):
        run(args)
    else:
        p.error("Provide --output and either --forced-only or --forced-run")
