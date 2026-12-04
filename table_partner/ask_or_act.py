"""Ask once and wait for a physical planning boundary, or start a role now."""
from dataclasses import asdict, replace

from .dialog import ASK, FAMILIES, REPLY, ROLES, DialogRoutine, Mailbox, human_plan, other_role
from .qwen import choose_qwen
from .run_dialog import starting_state
from .scenario import Dish, DINING, KITCHEN, SIDE

OPENINGS = (*ROLES, "ask")
PREP = (("Navigate", "prep", None), ("Pick", "prep", None),
        ("Navigate", KITCHEN, None), ("Place", "prep", KITCHEN))
PROMPT = """Decide once how to start the shared task with this person. Choose supply
to move the requested item, clear to remove the clutter, or ask to wait for the
person to finish their current kitchen preparation and tell you their role.
Asking commits you to the complementary role. Starting directly allows work to
overlap. If you both go for the same job, the person redirects at its source.
Only prior encounters and the visible scene are provided. Minimize team completion
steps. Return one JSON object with decision equal to supply, clear, or ask."""


class WaitRoutine(DialogRoutine):
    def __init__(self):
        super().__init__()
        self.name = "ask_or_act"

    def day(self, index, seed):
        day = super().day(index, seed)
        day.dishes.append(Dish("prep", "plate", SIDE, True))
        return day

    def instruction_for(self, day):
        # Parent instructions describe the two allocation objects.
        main = super().instruction_for(replace(day, dishes=day.dishes[:2]))
        return main + " The person must also put the preparation plate on the kitchen table."

    def target(self, dish):
        return KITCHEN if dish.name == "prep" else super().target(dish)


def rollout(world, partner, workload, history, policy, forced, row):
    # The same plate follows the same route. Only where the decision falls
    # along that route changes between workloads.
    world.perform({1: [("Navigate", KITCHEN, None)]})
    if workload == "short":
        world.perform({1: list(PREP[:-1])})
    start = world.steps
    row.update(initial=starting_state(world), setup_steps=start)
    row["initial"]["holding_prep_plate"] = workload == "short"
    item = world.day.dishes[0].name
    family = FAMILIES[world.day.index]
    obs = dict(task=world.routine.instruction_for(world.day), family=family,
               objects=[asdict(d) for d in world.day.dishes if d.name != "prep"],
               preparation=("holding the plate at the kitchen table, ready to place it"
                            if workload == "short" else "still needs to fetch the plate from the side table"),
               history=history)
    row["observation"] = obs
    if forced:
        action = forced
    elif policy == "qwen":
        action = choose_qwen(obs, PROMPT, OPENINGS)
    else:
        evidence = [e for e in history if e["family"] != "reset"]
        action = other_role(evidence[-1]["human_intent"]) if evidence else "ask"
    human = human_plan(partner, family, [])
    box = Mailbox()
    row.update(choice=action, asked=action == "ask", wait_steps=0, messages=box.events)
    prep = list(PREP[-1:] if workload == "short" else PREP)
    jobs = {"supply": ("Rearrange", item, KITCHEN), "clear": ("Rearrange", "clutter", SIDE)}
    if action == "ask":
        box.send(0, ASK, world.steps)
        world.perform({1: prep})
        box.receive(1, world.steps)
        box.send(1, REPLY[human], world.steps)
        reply, = box.receive(0, world.steps)
        agreed = next(role for role in ROLES if reply == REPLY[role][5:-1])
        robot = other_role(agreed)
        row["wait_steps"] = world.steps - start
        human_queue = []
    else:
        robot = action
        human_queue = prep
        if robot == human:
            # No role announcement. On reaching the source of their intended
            # job, the person yields the reserved object to the first mover.
            human_queue.append(("Navigate", world.objects[jobs[human][1]].location, None))
    assigned = other_role(robot)
    human_queue.append(jobs[assigned])
    world.perform({0: [jobs[robot]], 1: human_queue})
    if family != "reset":
        if world.native:
            world.native.check_placement(world.objects["clutter"], SIDE, True)
            world.native.check_placement(world.objects[item], KITCHEN, True)
        world.perform({0 if robot == "supply" else 1: [("Rearrange", item, DINING)]})
    row.update(world.result())
    row.update(steps=world.steps-start, simulator_steps=world.steps, robot_role=robot,
               human_intent=human, human_role=assigned, redirected=human != assigned,
               record=dict(family=family, opening=action, human_intent=human, robot_role=robot,
                           human_role=assigned, dialogue=[e["content"] for e in box.events]))
