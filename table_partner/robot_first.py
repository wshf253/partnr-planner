"""Paired robot-first dish cleanup trials with scripted partner responses."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import random

from .native import HabitatSession, generate
from .routines import Routine, World
from .scenario import Day, Dish, DINING, KITCHEN, SIDE

ACTIONS = ("stage_cup", "collect_plate")
PARTNERS = ("keep_washing", "switch_to_plates")
DAYS = 4


class RobotFirst(Routine):
    def __init__(self):
        super().__init__("robot_first")

    def day(self, index, seed):
        rng = random.Random(f"robot_first/{seed}/{index}")
        dishes = [Dish("cup", "cup", DINING, False),
                  Dish("plate", "plate", DINING, True),
                  Dish("second_plate", "plate", rng.choice([SIDE, DINING]), True)]
        return Day(index, dishes, 0, False)


def rollout(world, partner, action):
    # Setup places the robot at the pickup table and the person at the kitchen table.
    world.perform({0: [("Navigate", "cup", None)], 1: [("Navigate", KITCHEN, None)]})
    start = world.steps
    if world.native:
        sim = world.native.env.sim
        agents = [sim.agents_mgr[i].articulated_agent for i in (0, 1)]
        manager = sim.get_rigid_object_manager()
        poses = [[*agent.base_pos, agent.base_rot] for agent in agents]
        poses.extend(manager.get_object_by_handle(world.native.objects[d.name]).translation
                     for d in world.day.dishes)
        start_positions = [[round(float(x), 5) for x in pose] for pose in poses]
    else:
        start_positions = list(world.positions.values())
    opening = ("cup", "faucet") if action == "stage_cup" else ("plate", KITCHEN)
    world.perform({0: [("Rearrange", *opening)]})
    committed = world.steps
    if action == "stage_cup":
        # The configured human Clean skill acts in place. Approach the staged
        # cup after the handoff (or after the intervening plate collection).
        wash = [("Navigate", "cup", None), ("Clean", "cup", None),
                ("Rearrange", "cup", KITCHEN)]
        if partner == "switch_to_plates":
            response = "collect_plate"
            world.perform({0: world.move(0, "second_plate"), 1: world.move(1, "plate") + wash})
        else:
            response = "wash"
            world.perform({0: world.move(0, "plate") + world.move(0, "second_plate"), 1: wash})
    else:
        response = "wash"
        world.perform({0: world.move(0, "second_plate"), 1: world.move(1, "cup")})
    return dict(world.result(), setup_steps=start, opening_steps=committed-start,
                completion_steps=world.steps-start, response=response, start_positions=start_positions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("symbolic", "habitat"), default="symbolic")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--partner", choices=PARTNERS)
    args = parser.parse_args()
    routine = RobotFirst()
    if args.generate or args.backend == "habitat":
        if not args.dataset:
            parser.error("--dataset required for generation and Habitat")
    if args.generate:
        generate(args.dataset, DAYS, args.seed, routine.day, routine)
        return
    if not args.output:
        parser.error("--output required")
    failures = 0
    with args.output.open("x") as out:
        for day in range(DAYS):
            for partner in ([args.partner] if args.partner else PARTNERS):
                for action in ACTIONS:
                    row = dict(day=day+1, partner=partner, action=action, seed=args.seed,
                               routine=routine.name, backend=args.backend)
                    try:
                        session = (closing(HabitatSession(args.dataset, args.seed))
                                   if args.backend == "habitat" else nullcontext())
                        with session as native:
                            if native and native.episodes[day].info["table_partner"]["protocol"] != routine.name:
                                raise ValueError("Dataset protocol mismatch")
                            spec = native.start(day) if native else routine.day(day, args.seed)
                            world = World(spec, routine, native)
                            row["initial"] = [asdict(d) for d in spec.dishes]
                            if native:
                                row["clean_retries"] = native.clean_retries
                            row.update(rollout(world, partner, action))
                    except Exception as exc:
                        row.update(success=False, error=str(exc))
                    failures += int(not row["success"])
                    out.write(json.dumps(row) + "\n")
                    out.flush()
    if failures:
        raise SystemExit(f"{failures} failed trials")


if __name__ == "__main__":
    main()
