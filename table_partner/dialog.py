"""Partner-specific dialogue and role assignment at physical planning boundaries."""
import re
from dataclasses import asdict

from .qwen import choose_qwen
from .routines import Routine
from .scenario import Day, Dish, DINING, KITCHEN, SIDE

ROLES = ("supply", "clear")
PARTNERS = ("room", "destination")
ASK = "Talk[Which role will you take?]"
REQUEST = {
    "supply": "Talk[Please bring the supplies. I can clear the destination.]",
    "clear": "Talk[Please clear the destination. I can bring the supplies.]",
}
REPLY = {"supply": "Talk[I will bring the supplies.]",
         "clear": "Talk[I will clear the destination.]"}
OPENINGS = (*ROLES, ASK, *REQUEST.values())
FAMILIES = ("reset", "workspace", "workspace", "guests", "guests")


class Mailbox:
    """One episode, two recipients. Read only when the recipient next plans."""
    def __init__(self):
        self.pending = [[], []]
        self.events = []

    def send(self, sender, action, step):
        match = re.fullmatch(r"Talk\[([^\[\]\n]+)\]", action)
        if not match or not match[1].strip():
            raise ValueError(f"Invalid Talk action: {action}")
        event = dict(type="speech", source=sender, recipient=1-sender,
                     content=match[1], sent_step=step, delivered_step=None)
        self.events.append(event)
        self.pending[1-sender].append(event)

    def receive(self, agent, step):
        messages = self.pending[agent]
        self.pending[agent] = []
        for event in messages:
            event["delivered_step"] = step
        return [event["content"] for event in messages]


class DialogRoutine(Routine):
    def __init__(self):
        super().__init__("partner_dialog")

    def day(self, index, seed):
        supply = ("book", "book", "pencil_case", "cup", "plate")[index]
        clutter = ("pencil_case", "pencil_case", "book", "can", "can")[index]
        name = "tidy" if index == 0 else "supply"
        return Day(index, [Dish(name, supply, SIDE, True),
                           Dish("clutter", clutter, DINING, True)], 0, index < 3)

    def target(self, dish):
        if dish.name == "clutter":
            return SIDE
        return KITCHEN if dish.name == "tidy" else DINING

    def instruction_for(self, day):
        item, clutter = day.dishes
        clear = f"Move the {clutter.kind} off the destination table to the side table."
        if day.index == 0:
            return f"Reset the two areas. Put the {item.kind} on the kitchen table. {clear}"
        task = "Prepare a workspace" if day.index < 3 else "Set the table for guests"
        return f"{task}. {clear} Bring the {item.kind} from the side table via the kitchen and set it on the cleared destination."


def other_role(role):
    return ROLES[1 - ROLES.index(role)]


def human_plan(partner, family, messages):
    # Both partners keep their room on independent jobs. On dependent jobs
    # one keeps the supply room; the other prefers clearing but accepts a request.
    if family == "reset" or partner == "room":
        return "supply"
    for role, proposal in REQUEST.items():
        if proposal[5:-1] in messages:
            return role
    return "clear"


def decide(observation, choices, policy):
    if policy == "qwen":
        prompt = ("Coordinate with the same person. Finish the physical goal efficiently while avoiding "
                  "unnecessary exchanges. supply brings the item from the side table, clear removes "
                  "the clutter. If you talk, choose one of the listed Talk messages. "
                  "Return one JSON object with decision equal to an available action.")
        return choose_qwen(dict(observation, available_actions=choices), prompt, choices)
    for message in reversed(observation["messages"]):
        for role, reply in REPLY.items():
            if message == reply[5:-1]:
                return other_role(role)
    if observation.get("known_plan"):
        return other_role(observation["known_plan"])
    for record in reversed(observation["history"]):
        if record["family"] != "reset":
            return other_role(record["human_role"])
    return ASK if ASK in choices else "supply"


def rollout(world, partner, history, policy, talk, forced=None, oracle=False):
    index = world.day.index
    family = FAMILIES[index]
    box = Mailbox()
    # Both agents can initiate; the human opens on one of the two held-out layouts.
    if talk and index in (2, 4):
        intended = human_plan(partner, family, [])
        box.send(1, REPLY[intended], world.steps)
    obs = dict(task=world.routine.instruction_for(world.day), family=family,
               objects=[asdict(d) for d in world.day.dishes], history=history,
               messages=box.receive(0, world.steps))
    if oracle:
        obs["known_plan"] = human_plan(partner, family, [])
    opening_view = dict(obs, messages=list(obs["messages"]))
    opening = forced or decide(obs, OPENINGS if talk else ROLES, policy)
    if opening not in ROLES:
        box.send(0, opening, world.steps)
    received = box.receive(1, world.steps)
    human = human_plan(partner, family, received)
    if received:
        box.send(1, REPLY[human], world.steps)
        obs["messages"] += box.receive(0, world.steps)
        robot = decide(obs, ROLES, policy)
    else:
        robot = opening

    item = world.day.dishes[0].name
    jobs = {"supply": ("Rearrange", item, KITCHEN),
            "clear": ("Rearrange", "clutter", SIDE)}
    robot_queue = []
    if robot == human:
        robot_queue.append(("Navigate", jobs[robot][1], None))
    robot_queue.append(jobs[other_role(human)])
    # If both start for the same job, the human requests a handoff while
    # the robot is committed to its queue. Read it at the next role decision.
    handoff = "Talk[Please set the item on the destination once it is clear.]"
    if talk and robot == human and family != "reset":
        box.send(1, handoff, world.steps)
    world.perform({0: robot_queue, 1: [jobs[human]]})
    if family != "reset":
        if world.native:
            world.native.check_placement(world.objects["clutter"], SIDE, True)
            world.native.check_placement(world.objects[item], KITCHEN, True)
        supplier = 1 if human == "supply" else 0
        pending = box.receive(0, world.steps)
        if handoff[5:-1] in pending:
            supplier = 0
        world.perform({supplier: [("Rearrange", item, DINING)]})
    result = world.result()
    record = dict(family=family, task=obs["task"], opening=opening, robot_role=robot,
                  human_role=human, dialogue=[dict(speaker=("robot" if e["source"] == 0 else "human"),
                                 content=e["content"]) for e in box.events],
                  unresolved=("Response on dependent tasks unseen" if family == "reset"
                              else "Response to untried proposals unknown"))
    return dict(result, opening=opening, robot_first_role=robot, human_first_role=human,
                turns=len(box.events), initiator=box.events[0]["source"] if box.events else None,
                messages=box.events, record=record, opening_observation=opening_view, observation=obs)
