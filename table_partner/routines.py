"""Controlled coffee allocations and experience-matched cleanup trials."""
import argparse
from collections import deque
from contextlib import closing, nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

from .native import HabitatSession, generate
from .routes import route_day, routes
from .qwen import choose_qwen
from .scenario import Day, Dish, DINING, KITCHEN, SIDE


class Routine:
    def __init__(self, name):
        self.name = name
        self.instruction = (
            "Fill and power on the electric kettle, put it and the can on the kitchen table, "
            "and put both cups on the dining table." if name == "coffee" else
            "Clear all plates and cups to the kitchen table, washing dirty cups first."
        )

    def day(self, index, seed):
        rng = random.Random(f"{self.name}/{seed}/{index}")
        if self.name == "routes":
            return route_day(index, rng)
        if self.name == "coffee":
            dishes = [Dish("kettle", "electric_kettle", DINING, True),
                      Dish("can", "can", SIDE, True), Dish("cup1", "cup", KITCHEN, True),
                      Dish("cup2", "cup", SIDE, True)]
        else:
            # Large/dirty, small/dirty, large/clean supports. Evaluation repeats
            # the crossed contexts with independent placements and plate counts.
            high, dirty = [(True, True), (False, True), (True, False),
                           (True, False), (False, True), (True, True), (False, False)][index]
            dishes = [Dish(f"p{i}", "plate", rng.choice([DINING, SIDE]), True)
                      for i in range((5 if high else 3) + int(index >= 3))]
            dishes += [Dish("c0", "cup", DINING, True), Dish("c1", "cup", SIDE, not dirty)]
        return Day(index, dishes, 0, index < 3)

    def target(self, dish):
        return DINING if self.name == "coffee" and dish.kind == "cup" else KITCHEN

    def initial_states(self, dish):
        if dish.kind == "electric_kettle":
            return {"is_filled": False, "is_powered_on": False}
        return {"is_clean": dish.clean} if dish.kind == "cup" else {}

    def goal_states(self, dish):
        return list(self.initial_states(dish))


class World:
    """Run both agents' queues together. Symbolic distances use a toy floor plan."""
    def __init__(self, day, routine, native):
        self.native, self.day, self.routine = native, day, routine
        self.steps = 0
        self.trace = []
        self.busy = {0: 0, 1: 0}
        self.positions = {0: 2, 1: 0}
        self.places = {KITCHEN: 0, DINING: 8, SIDE: 11, "faucet": 1}
        if routine.name == "routes":
            self.places[SIDE] = -11  # Two corridors on opposite sides of the kitchen.
        self.objects = {d.name: d for d in day.dishes}
        self.states = {d.name: routine.initial_states(d) for d in day.dishes}

    def distance(self, agent, name):
        if self.native:
            graph = self.native.env.world_graph[agent]
            origin = self.native.env.sim.agents_mgr[agent].articulated_agent.base_pos
            target = graph.get_node_from_name(self.native.names[name]).properties["translation"]
            return math.dist(origin, target)
        return abs(self.positions[agent] - self.places[self.objects[name].location])

    def perform(self, tasks):
        # Tasks are lists of (skill, object, destination) per agent.
        if self.native:
            n = self.native
            def resolve(name):
                return n.faucet if name == "faucet" else n.names[name]
            queues = {}
            for agent, actions in tasks.items():
                q = deque()
                for skill, name, dest in actions:
                    arg = resolve(name)
                    if dest:
                        arg = f"{arg},on,{resolve(dest)},none,none"
                    q.append((skill, arg, None))
                if q:
                    queues[agent] = q
            busy = n.run_queues(queues, retry_clean_at_faucet=self.routine.name in ("robot_first", "cleanup_allocation", "parallel_cleanup"),
                                recover_staged_cups=self.routine.name == "parallel_cleanup")
            for agent, steps in busy.items():
                self.busy[agent] += steps
            self.steps = n.steps
        costs = []
        # Handoff times for the batch supplier (agent 0) precede the consumer in this pass.
        handoffs = {}
        for agent, actions in tasks.items():
            cost = 0
            waiting = 0
            for skill, name, dest in actions:
                if skill == "Handoff":
                    handoffs[name] = cost
                    continue
                if skill == "AwaitHandoff":
                    delay = max(0, handoffs[name] - cost)
                    waiting += delay
                    cost += delay
                    continue
                if skill == "Navigate" and name in self.places:
                    if not self.native:
                        cost += abs(self.positions[agent] - self.places[name]) + 1
                        self.positions[agent] = self.places[name]
                    continue
                dish = self.objects[name]
                if not self.native:
                    # Place begins with the object already held after Pick and Navigate.
                    pos = self.positions[agent] if skill == "Place" else self.places[dish.location]
                    cost += abs(pos - self.positions[agent]) + 1
                    if dest:
                        cost += abs(pos - self.places[dest]) + 1
                        pos = self.places[dest]
                    self.positions[agent] = pos
                if dest:
                    dish.location = dest
                if skill in ("Clean", "Fill", "PowerOn"):
                    state = {"Clean": "is_clean", "Fill": "is_filled", "PowerOn": "is_powered_on"}[skill]
                    self.states[name][state] = True
                    if skill == "Clean":
                        dish.clean = True
            costs.append(cost)
            if not self.native:
                self.busy[agent] += cost - waiting
        if not self.native:
            self.steps += max(costs)
        self.trace.append({"actions": tasks, "end": self.steps})

    def move(self, agent, name):
        dish = self.objects[name]
        actions = []
        if not dish.clean:
            assert agent == 1
            actions.extend([("Rearrange", name, "faucet"), ("Clean", name, None)])
        actions.append(("Rearrange", name, self.routine.target(dish)))
        return actions

    def result(self):
        valid = all(d.location == self.routine.target(d) and
                    all(self.states[d.name][s] for s in self.routine.goal_states(d))
                    for d in self.day.dishes)
        if self.native:
            valid = valid and bool(self.native.score(self.day))
        return dict(success=valid, steps=self.steps, trace=self.trace)


def coffee(world, profile, choice):
    world.perform({1: [("Rearrange", "kettle", "faucet"), ("Fill", "kettle", None),
                       ("Rearrange", "kettle", KITCHEN), ("PowerOn", "kettle", None)]})
    distances = {k: world.distance(1, k) for k in ("can", "cup1")}
    human = "can" if profile == "batch" else min(distances, key=distances.get)
    # Both commit from the same pre-action state. A robot pursuing the same
    # object redirects after approach, before either agent tries to grasp it.
    world.perform({0: [("Navigate", choice, None)], 1: [("Navigate", human, None)]})
    robot = "cup1" if human == "can" else "can"
    world.perform({0: world.move(0, robot), 1: world.move(1, human)})
    world.perform({0: world.move(0, "cup2")})
    return dict(world.result(), robot_choice=choice, human_choice=human, distances=distances)


def cleanup(world, profile, history, policy, support):
    plates = [d.name for d in world.day.dishes if d.kind == "plate"]
    world.perform({1: world.move(1, plates.pop(0))})
    dirty = not world.objects["c1"].clean
    context = dict(remaining=len(plates)+2, dirty=dirty)
    busy = context["remaining"] >= 6
    if policy in ("join", "separate"):
        choice = policy
    elif support:
        choice = "join"
    elif policy == "qwen":
        choice = choose_qwen(dict(context, history=history),
            "The person started clearing plates. Choose join (another plate) if they will "
            "switch to cups when helped, otherwise separate (a clean cup). Infer from prior "
            'observations. Return {"decision":"join"} or {"decision":"separate"}.')
    else:
        nearest = sorted(history, key=lambda h: (h["dirty"] != dirty) +
                         abs(h["remaining"] - context["remaining"])/3)
        choice = "join" if nearest and nearest[0]["human_next"] == "cup" else "separate"
    switch_condition = {"load": busy, "washing": dirty, "both": busy and dirty}
    switches = choice == "join" and switch_condition[profile]
    robot = plates.pop() if choice == "join" else "c0"
    # Even after a robot takes one plate, the human must have a genuine stay option.
    next_item = "c1" if switches else plates.pop(0)
    world.perform({0: world.move(0, robot), 1: world.move(1, next_item)})
    pending = [d for d in world.day.dishes if d.location != KITCHEN]
    while pending:
        human = pending.pop(next((i for i,d in enumerate(pending) if not d.clean), 0))
        tasks = {1: world.move(1, human.name)}
        if pending:
            tasks[0] = world.move(0, pending.pop(0).name)
        world.perform(tasks)
    return dict(world.result(), choice=choice, evidence=dict(context, human_next=world.objects[next_item].kind))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("routine", choices=["coffee", "cleanup", "routes"])
    p.add_argument("--backend", choices=["symbolic", "habitat"], default="symbolic")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--policy", choices=["reference", "qwen"], default="qwen")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--cleanup-partner", choices=("load", "washing", "both"),
                   help="run one independent cleanup partner, including its experience days")
    p.add_argument("--forced-allocation", action="store_true", help="compare join and separate on cleanup evaluation days")
    args = p.parse_args()
    if args.forced_allocation and (args.routine == "coffee" or args.generate):
        p.error("--forced-allocation requires a cleanup run")
    if args.cleanup_partner and args.routine == "coffee":
        p.error("--cleanup-partner applies to cleanup only")
    routine = Routine(args.routine)
    dataset = args.dataset or Path(f"data/table_partner/{routine.name}-{args.seed}.json.gz")
    if args.generate:
        generate(dataset, 1 if routine.name == "coffee" else 7, args.seed, routine.day, routine)
        return
    if not args.output:
        p.error("--output is required for runs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy_label = "forced" if args.forced_allocation else args.policy
    failures = 0
    with args.output.open("x") as out:
        initial_states = {}

        def trial(index, profile, condition, callback):
            nonlocal failures
            row = dict(routine=routine.name, day=index+1, partner=profile, condition=condition,
                       backend=args.backend, seed=args.seed, policy="scripted" if routine.name == "coffee" else policy_label)
            try:
                session = closing(HabitatSession(dataset, args.seed)) if args.backend == "habitat" else nullcontext()
                with session as native:
                    if native and native.episodes[index].info["table_partner"].get("protocol") != routine.name:
                        raise ValueError("Dataset protocol mismatch")
                    day = native.start(index) if native else routine.day(index, args.seed)
                    row["initial"] = [asdict(d) for d in day.dishes]
                    if native:
                        graph = native.env.world_graph[1]
                        poses = [list(map(float, native.env.sim.agents_mgr[a].articulated_agent.base_pos))
                                 for a in (0, 1)]
                        locations = [graph.get_node_from_name(native.names[d.name]).properties["translation"]
                                     for d in day.dishes]
                        state = [[round(float(x), 5) for x in pos] for pos in poses + locations]
                        row["start_positions"] = state
                        if initial_states.setdefault(index, state) != state:
                            raise RuntimeError("Unmatched agent or object starting positions")
                    row.update(callback(World(day, routine, native)))
            except Exception as exc:
                row.update(success=False, error=str(exc))
            out.write(json.dumps(row) + "\n")
            out.flush()
            failures += int(not row["success"])
            return row
        if routine.name == "coffee":
            for profile in ("batch", "nearest"):
                for choice in ("can", "cup1"):
                    trial(0, profile, choice, lambda w: coffee(w, profile, choice))
        else:
            rollout = routes if routine.name == "routes" else cleanup
            for profile in ([args.cleanup_partner] if args.cleanup_partner else ("load", "washing", "both")):
                if args.forced_allocation:
                    for i in range(3, 7):
                        for choice in (("plate", "cup") if routine.name == "routes" else ("join", "separate")):
                            trial(i, profile, choice, lambda w: rollout(w, profile, [], choice, False))
                    continue
                history = []
                for i in range(3):
                    row = trial(i, profile, "experience", lambda w: rollout(w, profile, [], args.policy, True))
                    if not row["success"]:
                        break
                    history.append(row["observations"] if routine.name == "routes" else row["evidence"])
                if len(history) == 3:
                    for i in range(3, 7):
                        for count in (0, 1, 3):
                            trial(i, profile, f"history_{count}", lambda w: rollout(
                                w, profile, history[:count], args.policy, False))
    if failures:
        raise SystemExit(f"{failures} failed trials; inspect {args.output}")


if __name__ == "__main__":
    main()
