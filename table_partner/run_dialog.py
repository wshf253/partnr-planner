"""Fresh two-agent episodes for the multi-day communication pilot."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from .dialog import ASK, FAMILIES, PARTNERS, REQUEST, ROLES, DialogRoutine, rollout
from .native import HabitatSession, generate
from .routines import World


def starting_state(world):
    state = dict(objects=[asdict(d) for d in world.day.dishes])
    if world.native:
        n = world.native
        sim = n.env.sim
        agents = [sim.agents_mgr[a].articulated_agent for a in (0, 1)]
        poses = [[*a.base_pos, a.base_rot] for a in agents]
        manager = sim.get_rigid_object_manager()
        poses.extend(manager.get_object_by_handle(n.objects[d.name]).translation for d in world.day.dishes)
        state["poses"] = [[round(float(x), 5) for x in pose] for pose in poses]
    else:
        state["poses"] = list(world.positions.values())
    return state


def report(rows):
    evaluation = [r for r in rows if r["phase"] == "evaluation"]
    matched = {key for key in {(r["partner"], r["day"]) for r in evaluation}
               if all(r["success"] for r in evaluation if (r["partner"], r["day"]) == key)}
    result = {}
    for condition in dict.fromkeys(r["condition"] for r in evaluation):
        group = [r for r in evaluation if r["condition"] == condition]
        pairs = [r for r in group if (r["partner"], r["day"]) in matched]
        result[condition] = dict(n=len(group), successes=sum(r["success"] for r in group),
                                 paired_n=len(pairs),
                                 mean_steps=mean(r["steps"] for r in pairs) if pairs else None,
                                 mean_turns=mean(r["turns"] for r in pairs) if pairs else None)
    return result


def run(args):
    routine = DialogRoutine()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "episodes.jsonl").exists():
        raise FileExistsError(f"Run already exists: {args.output}")
    dataset = args.dataset or args.output / "episodes.json.gz"
    if args.backend == "habitat" and not args.dataset:
        generate(dataset, len(FAMILIES), args.seed, routine.day, routine)
    starts = {}
    rows = []
    histories = {p: [] for p in PARTNERS}
    with (args.output / "episodes.jsonl").open("x") as log:
        def episode(index, partner, phase, label, history, talk, opening=None, oracle=False):
            row = dict(seed=args.seed, day=index+1, family=FAMILIES[index], partner=partner,
                       backend=args.backend, policy=args.policy, phase=phase, condition=label)
            session = (lambda: closing(HabitatSession(dataset, args.seed))) if args.backend == "habitat" else nullcontext
            try:
                with session() as native:
                    if native and native.episodes[index].info["table_partner"]["protocol"] != routine.name:
                        raise ValueError("Expected partner_dialog dataset")
                    day = native.start(index) if native else routine.day(index, args.seed)
                    world = World(day, routine, native)
                    state = starting_state(world)
                    if starts.setdefault(index, state) != state:
                        raise ValueError("Unmatched initial agent or object positions")
                    row["initial"] = state
                    row.update(rollout(world, partner, history, args.policy, talk, opening, oracle))
            except Exception as exc:
                row.update(success=False, error=str(exc))
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            return row

        if args.check_delivery:
            ask = episode(3, "destination", "check", "ask", [], True, ASK)
            proposal = episode(3, "destination", "check", "propose", [], True, REQUEST["supply"])
            for row in (ask, proposal):
                if not row["success"]:
                    raise RuntimeError(f"Delivery check failed; inspect {log.name}")
                if [e["recipient"] for e in row["messages"]] != [1, 0] or any(
                    e["delivered_step"] is None for e in row["messages"]
                ):
                    raise RuntimeError("Expected exactly one delivery in each direction")
            for agent in (0, 1):
                if ask["trace"][0]["actions"][agent] == proposal["trace"][0]["actions"][agent]:
                    raise RuntimeError(f"Agent {agent}'s executed queue did not change")
            print(f"Both recipients acted on the exchange; see {log.name}")
            return

        for index in range(3):
            for partner in PARTNERS:
                talk = not args.silent_experience
                row = episode(index, partner, "experience", "dialog" if talk else "silent",
                              list(histories[partner]), talk)
                if row["success"]:
                    histories[partner].append(row["record"])
                else:
                    raise RuntimeError(f"Experience failed; inspect {log.name}")
        memory = args.output / "partner_records.json"
        memory.write_text(json.dumps(histories, indent=2) + "\n")
        histories = json.loads(memory.read_text())
        for index in range(3, len(FAMILIES)):
            for i, partner in enumerate(PARTNERS):
                for opening in (*ROLES, ASK):
                    episode(index, partner, "evaluation", f"forced_{opening}", [], True, opening)
                episode(index, partner, "evaluation", "none", [], True)
                episode(index, partner, "evaluation", "oracle", [], True, oracle=True)
                for count in (1, 3):
                    for source, owner in (("own", partner), ("swapped", PARTNERS[1-i])):
                        episode(index, partner, "evaluation", f"{source}_{count}",
                                histories[owner][:count], True)
                episode(index, partner, "evaluation", "own_3_silent", histories[partner], False)
    summary = report(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if any(not r["success"] for r in rows):
        raise SystemExit("Some trials failed; see episodes.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("symbolic", "habitat"), default="habitat")
    parser.add_argument("--policy", choices=("reference", "qwen"), default="qwen")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--silent-experience", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--check-delivery", action="store_true",
                        help="run two controlled request/reply episodes with the reference planner")
    args = parser.parse_args()
    if args.check_delivery:
        args.policy = "reference"
    run(args)
