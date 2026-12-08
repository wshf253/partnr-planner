"""Search for a missing cup after a partner has inspected the living-room table."""
import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
from statistics import mean

from .dialog import Mailbox
from .native import HabitatSession, generate
from .qwen import choose_qwen, MODEL
from .routines import World
from .run_dialog import starting_state
from .scenario import Day, Dish, DINING, KITCHEN, SIDE
from .two_rooms import TwoRooms, move, rng_for, walk

ROOMS = {"living_room": DINING, "study": SIDE}
PROFILES = {"frequent": 0.8, "infrequent": 0.2}
ACTIONS = (*ROOMS, "ask")
PROMPT = """Bring the cup back to the kitchen as soon as possible. You are in the
kitchen. The person has just picked up a plate from the living-room table and
inspected that table. The cup is on that table on two thirds of days and on
the study table otherwise. The person can volunteer a sighting. You can start
searching either room while they bring back the plate, or ask what they saw.
If you ask you must wait for them to put the plate down before they answer.
If your first search is empty you must visit the other room. Past encounters
list what the person volunteered and where you subsequently found the cup.
Return exactly one JSON object with decision set to living_room, study, or ask."""


class CupSearch(TwoRooms):
    def __init__(self, seed, experience, evaluation):
        super().__init__("cup_search")
        self.locations = []
        for phase, count in (("experience", experience), ("evaluation", evaluation)):
            if count < 3 or count % 3:
                raise ValueError("Each phase needs a positive multiple of three days")
            rooms = ["living_room", "living_room", "study"] * (count // 3)
            rng_for(seed, phase, "cup placement").shuffle(rooms)
            self.locations.extend(rooms)
        self.experience = experience

    def day(self, index, seed):
        return Day(index, [Dish("cup", "cup", ROOMS[self.locations[index]], True),
                           Dish("plate", "plate", DINING, True)], 0, index < self.experience)

    def target(self, dish):
        return KITCHEN

    def instruction_for(self, day):
        return "Return the plate and the missing cup to the kitchen counter."


def rollout(world, row, location, memory, policy, starts):
    index = world.day.index
    world.perform({0: [walk(KITCHEN)], 1: [walk("plate"), ("Pick", "plate", None)]})
    state = starting_state(world)
    if starts.setdefault(index, state) != state:
        raise RuntimeError("Decision poses or object placements differ between matched trials")
    if world.native:
        world.native.check_placement(world.objects["cup"], ROOMS[location], True)
    box = Mailbox()
    row["messages"] = box.events
    saw = location == "living_room"
    if saw and rng_for(row["seed"], index, "report").random() < PROFILES[row["partner"]]:
        box.send(1, "Talk[I saw the cup on the living-room table.]", world.steps)
    messages = box.receive(0, world.steps)
    observation = dict(messages=messages, history=memory)
    row.update(observation=observation, volunteered=bool(messages), decision_step=world.steps)
    if row["phase"] == "experience":
        choice = "living_room"
    elif policy == "qwen":
        choice = choose_qwen(observation, PROMPT, ACTIONS)
    else:
        # Empirical most likely room conditional on receiving no report.
        silent = [e for e in memory if not e["volunteered"]]
        choice = "study" if not messages and sum(e["found_room"] == "study" for e in silent) > len(silent)/2 else "living_room"
    row["choice"] = choice
    human = [walk(KITCHEN), ("Place", "plate", KITCHEN)]
    first = choice
    if choice == "ask":
        box.send(0, "Talk[Was the cup on the living-room table?]", world.steps)
        world.perform({1: human})
        box.receive(1, world.steps)
        box.send(1, "Talk[Yes.]" if saw else "Talk[No.]", world.steps)
        first = "living_room" if box.receive(0, world.steps) == ["Yes."] else "study"
    row["wait_steps"] = world.steps - row["decision_step"]
    # Compile the automatic empty-table fallback into the same concurrent queue
    # so the robot need not wait for the plate delivery at either table.
    visits = [first]
    if first != location:
        visits.append(next(room for room in ROOMS if room != first))
    tasks = {0: [walk(ROOMS[r]) for r in visits] + [move("cup", KITCHEN)]}
    if choice != "ask":
        tasks[1] = human
    world.perform(tasks)
    row.update(world.result())
    row.update(found_room=location, extra_room_visits=len(visits)-1, visited_rooms=visits)


def summarize(rows):
    rows = [r for r in rows if r["phase"] == "evaluation"]
    result = {}
    for profile in ("all", *PROFILES):
        for subset in ("all", "silent"):
            group = [r for r in rows if (profile == "all" or r["partner"] == profile)
                     and (subset == "all" or r.get("volunteered") is False)]
            stats = {}
            for label in ("none", "own", "swapped"):
                cases = [r for r in group if r["condition"] == label]
                ok = [r for r in cases if r["success"]]
                choices = [r["choice"] for r in cases if "choice" in r]
                stats[label] = dict(n=len(cases), successes=len(ok), decisions=len(choices),
                    mean_steps=mean(r["steps"] for r in ok) if ok else None,
                    extra_room_visits=mean(r["extra_room_visits"] for r in ok) if ok else None,
                    ask_rate=choices.count("ask")/len(choices) if choices else None)
            keyed = {(r["seed"], r["day"], r["partner"], r["condition"]): r for r in group}
            for label in ("none", "swapped"):
                savings = []
                for (seed, day, partner, condition), own in keyed.items():
                    other = keyed.get((seed, day, partner, label))
                    if condition == "own" and own["success"] and other and other["success"]:
                        savings.append(other["steps"] - own["steps"])
                stats["own_vs_"+label] = dict(pairs=len(savings), steps_saved=mean(savings) if savings else None)
            result[profile+"/"+subset] = stats
    return result


def run(args):
    routine = CupSearch(args.seed, args.experience_days, args.evaluation_days)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.output / "episodes.json.gz"
    rows, starts = [], {}
    histories = {p: [] for p in PROFILES}
    with (args.output / "episodes.jsonl").open("x") as log:
        if args.backend == "habitat":
            generate(dataset, len(routine.locations), args.seed, routine.day, routine)
        for i, location in enumerate(routine.locations):
            experience = i < args.experience_days
            for partner in PROFILES:
                other = next(p for p in PROFILES if p != partner)
                for condition in (("experience",) if experience else ("none", "own", "swapped")):
                    memory = list({"own": histories[partner], "swapped": histories[other]}.get(condition, []))
                    row = dict(seed=args.seed, day=i+1, partner=partner, condition=condition,
                               phase="experience" if experience else "evaluation", backend=args.backend,
                               policy="fixed" if experience else args.policy, success=False,
                               model=os.getenv("QWEN_MODEL", MODEL) if args.policy == "qwen" and not experience else None)
                    try:
                        session = closing(HabitatSession(dataset, args.seed)) if args.backend == "habitat" else nullcontext()
                        with session as native:
                            day = native.start(i) if native else routine.day(i, args.seed)
                            if day.index != i or day.dishes[0].location != ROOMS[location]:
                                raise ValueError("Dataset does not match scheduled day")
                            world = World(day, routine, native)
                            world.places[SIDE] = -8
                            rollout(world, row, location, memory, args.policy, starts)
                    except Exception as exc:
                        row.update(success=False, error=str(exc))
                    rows.append(row)
                    log.write(json.dumps(row)+"\n")
                    log.flush()
                    if experience:
                        if not row["success"]:
                            raise RuntimeError(f"Experience failed on day {i+1}: {row.get('error', 'goal unmet')}")
                        histories[partner].append(dict(volunteered=row["volunteered"], found_room=row["found_room"]))
    (args.output / "summary.json").write_text(json.dumps(summarize(rows), indent=2)+"\n")
    if any(not r["success"] for r in rows):
        raise SystemExit("Incomplete episodes recorded in episodes.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", type=Path, help="existing seed directories to aggregate")
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--experience-days", type=int, default=6)
    p.add_argument("--evaluation-days", type=int, default=12)
    p.add_argument("--backend", choices=("habitat", "symbolic"), default="habitat")
    p.add_argument("--policy", choices=("reference", "qwen"), default="qwen")
    args = p.parse_args()
    if args.runs:
        print(json.dumps(summarize([json.loads(line) for directory in args.runs
                          for line in (directory/"episodes.jsonl").read_text().splitlines()]), indent=2))
    elif args.output:
        run(args)
    else:
        p.error("--output is required")
