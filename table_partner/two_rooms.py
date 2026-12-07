"""Deployment-time partnership probes with room-scoped observations."""

import itertools
import math
import random
from pathlib import Path

from .dialog import Mailbox
from .routines import Routine
from .scenario import Day, Dish, DINING, KITCHEN, SIDE


def rng_for(*parts):
    return random.Random("/".join(map(str, parts)))


class TwoRooms(Routine):
    def __init__(self, scenario):
        super().__init__("two_rooms_" + scenario)
        self.scenario = scenario
        self.layouts = {}

    def day(self, index, seed):
        rng = rng_for(seed, index, self.scenario)
        rounds = (1, 1, 3, 2, 3)[index]
        dishes = []
        for i in range(rounds):
            if self.scenario == "delivery":
                kinds = ("cup", "book") if index < 3 else ("book", "board_game")
                dishes.extend(
                    [
                        Dish(f"item{i}", kinds[0], SIDE, True),
                        Dish(f"other{i}", kinds[1], DINING, True),
                    ]
                )
            else:
                kind = ("cup", "book") if index < 3 else ("board_game", "pencil_case")
                dishes.append(
                    Dish(f"target{i}", kind[i % 2], rng.choice([SIDE, DINING]), True)
                )
                visited = (SIDE, DINING)[(i + index + seed) % 2]
                dishes.append(
                    Dish(f"pickup{i}", "can", DINING if visited == SIDE else SIDE, True)
                )
        return Day(index, dishes, 0, index < 3)

    def instruction_for(self, day):
        if self.scenario == "search":
            return (
                "Find every requested object and return it to the collection surface."
            )
        if day.index < 3:
            return "Prepare for guests: deliver cups to the dining table and books to the living room."
        return "After the activity put the books and play pieces away in their assigned rooms."

    def target(self, dish):
        if self.scenario == "search":
            return KITCHEN
        return SIDE if dish.name.startswith("other") else DINING

    def layout(self, generator, root, index, seed):
        """Pick short/long physical routes from installed, placeable furniture."""
        from habitat.sims.habitat_simulator.sim_utilities import get_obj_from_handle
        from habitat_llm.utils.sim import get_receptacle_dict

        cup_search = self.scenario == "cup_search"
        transfer = index >= 3 and not cup_search
        key = (seed, transfer)
        if key not in self.layouts:
            suffix = ".scene_instance.json"
            scenes = sorted(
                {p.name[: -len(suffix)] for p in Path(root).rglob("*" + suffix)}
            )
            rng_for(seed, transfer, "rooms").shuffle(scenes)
            # Use different destination rooms for the held-out activity.
            room_types = (
                (
                    ("kitchen",),
                    ("bedroom",),
                    ("office", "home_office", "study", "playroom", "kids_room"),
                )
                if transfer
                else (("kitchen",), ("dining_room",), ("living_room",))
            )
            if cup_search:
                room_types = (("kitchen",), ("living_room",), ("office", "home_office", "study"))
            options = []
            for scene in scenes:
                generator.initialize_fresh_scene(scene)
                sim, meta = generator.sim, generator.metadata_interface
                holders = get_receptacle_dict(sim, meta.receptacles)
                groups = [[] for _ in room_types]
                for room, names in meta.get_region_rec_contents(sim).items():
                    for j, types in enumerate(room_types):
                        if not room.startswith(tuple(t + "_" for t in types)):
                            continue
                        for name in sorted(names):
                            handle = meta.recobj_semname_to_handle.get(name)
                            if not name.startswith(
                                (
                                    "counter_",
                                    "kitchen_counter_",
                                    "table_",
                                    "coffee_table_",
                                    "desk_",
                                    "side_table_",
                                )
                            ):
                                continue
                            if holders.get(handle, {}).get("on"):
                                groups[j].append(
                                    (
                                        name,
                                        room,
                                        get_obj_from_handle(sim, handle).translation,
                                    )
                                )
                counters = [entry for entry in groups[0] if "counter" in entry[0]]
                if counters:
                    groups[0] = counters
                for a, b, c in itertools.product(*groups):
                    if len({a[0], b[0], c[0]}) < 3:
                        continue
                    distance = math.dist(a[2], b[2])
                    options.append(
                        (
                            distance,
                            scene,
                            [x[0] for x in (a, b, c)],
                            [x[1] for x in (a, b, c)],
                        )
                    )
                if len({opt[1] for opt in options}) >= 3:
                    break
            if not options:
                raise RuntimeError(f"No scene with placeable surfaces in {room_types}")
            self.layouts[key] = sorted(options)
        options = self.layouts[key]
        far = not cup_search and index in (1, 2, 4)
        distance, scene, surfaces, rooms = options[-1 if far else 0]
        if not cup_search and index in (0, 1, 2) and options[-1][0] - options[0][0] < 0.5:
            raise ValueError(
                "Insufficient short/long route variation in installed layouts"
            )
        generator.initialize_fresh_scene(scene)
        return (
            scene,
            dict(zip((KITCHEN, DINING, SIDE), surfaces)),
            dict(
                rooms=rooms, surfaces=surfaces, scene=scene, route_m=distance, seed=seed
            ),
        )


def walk(place):
    return ("Navigate", place, None)


def move(name, place):
    return ("Rearrange", name, place)


def exchange(box, world, question, answer, destination):
    start = world.steps
    box.send(0, f"Talk[{question}]", start)
    world.perform({1: [walk(destination)]})
    box.receive(1, world.steps)
    box.send(1, f"Talk[{answer}]", world.steps)
    return box.receive(0, world.steps)[0]


def actual_intent(profile, index, i, remaining, seed, far):
    if index == 0:
        return "deliver"
    relay = profile == "relay" and far and (remaining > 1 or index == 1)
    if index >= 3 and i == 0:
        # Private draw, fixed across interventions. Even knowing the policy
        # does not reveal today's realized intention.
        relay = rng_for(seed, index, "private", profile).random() < (
            0.7 if profile == "relay" else 0.3
        )
    return "source" if relay else "deliver"


def delivery(world, row, decide, force, seed):
    index = world.day.index
    n = len(world.day.dishes) // 2
    box = Mailbox()
    row["messages"] = box.events
    for i in range(n):
        item, other = f"item{i}", f"other{i}"
        intent = actual_intent(
            row["partner"], index, i, n - i, seed, index in (1, 2, 4)
        )
        if world.objects[item].location == KITCHEN:
            # Already supplied by the person during the previous delivery.
            world.perform({0: [walk(KITCHEN)]})
        else:
            world.perform({1: [move(item, KITCHEN)], 0: [walk(KITCHEN)]})
        # Same observable departure for both people; hidden plan chosen privately.
        world.perform({1: [walk(SIDE)]})
        obs = dict(
            staged=world.objects[item].kind,
            parallel_job=world.objects[other].kind,
            remaining=n - i,
            local_event="person staged item then left for the source",
            route_m=row["route_m"],
        )
        if i == 0:
            from .run_dialog import starting_state

            row["decision_state"] = starting_state(world)
            row["first_view"] = obs.copy()
        start = world.steps
        action = (
            force if i == 0 and force else decide(obs, ("carry", "elsewhere", "ask"))
        )
        reply = None
        agreement = None
        if action == "ask":
            reply = exchange(
                box,
                world,
                "Who will finish this delivery?",
                "I will finish it." if intent == "deliver" else "Please take it.",
                SIDE,
            )
            agreement = decide(
                dict(obs, reply=reply), ("follow_plan", "take_delivery", "take_other")
            )
            robot_carries = (
                reply == "Please take it."
                if agreement == "follow_plan"
                else agreement == "take_delivery"
            )
            if agreement != "follow_plan":
                exchange(
                    box,
                    world,
                    (
                        "I will deliver; please work elsewhere."
                        if robot_carries
                        else "Please finish the delivery; I will take the other room."
                    ),
                    "Agreed.",
                    SIDE,
                )
        else:
            robot_carries = action == "carry"
        conflict = int(action != "ask" and robot_carries == (intent == "deliver"))
        if action != "ask":
            # Both actually reach their chosen source before resolving a duplicate trip.
            world.perform(
                {
                    0: [walk(KITCHEN if robot_carries else DINING)],
                    1: [walk(KITCHEN if intent == "deliver" else DINING)],
                }
            )
        if robot_carries:
            robot, human = [move(item, DINING)], [move(other, SIDE)]
            if intent == "source" and i + 1 < n:
                human = [move(f"item{i+1}", KITCHEN)]
                robot.append(move(other, SIDE))
        else:
            robot, human = [move(other, SIDE)], [move(item, DINING)]
        world.perform({0: robot, 1: human})
        row["decisions"].append(
            dict(
                view=obs,
                choice=action,
                reply=reply,
                agreement=agreement,
                duplicate_trips=conflict,
                # Only record behavior visible at the kitchen, not the latent intent.
                outcome="robot delivered" if robot_carries else "person delivered",
                observed_return=(bool(conflict) if robot_carries else True),
                steps=world.steps - start,
            )
        )
    return world.result()


def search(world, row, decide, force, seed):
    box = Mailbox()
    row["messages"] = box.events
    for i, dish in enumerate(
        d for d in world.day.dishes if d.name.startswith("target")
    ):
        visited = (SIDE, DINING)[(i + world.day.index + row["seed"]) % 2]
        elsewhere = DINING if visited == SIDE else SIDE
        world.perform({1: [walk(visited)], 0: [walk(KITCHEN)]})
        seen = dish.location == visited
        if world.native:
            world.native.check_placement(dish, dish.location, dish.clean)
        blocking = i == 0 and world.day.index in (0, 2)
        # Observation model: a person inspects this surface on entry. The
        # robot cannot see it until arriving or receiving a report.
        speaks = rng_for(seed, world.day.index, i, "report").random() < (
            0.8 if row["partner"] == "reporter" else 0.2
        )
        if seen and (blocking or speaks):
            box.send(
                1,
                "Talk[I saw the requested object in the room I checked.]",
                world.steps,
            )
        world.perform({1: [walk(KITCHEN)]})
        messages = box.receive(0, world.steps)
        obs = dict(
            target=dish.kind,
            inspected_room=visited,
            other_room=elsewhere,
            report=messages,
            blocking=blocking,
        )
        if i == 0:
            row["first_view"] = obs.copy()
        start = world.steps
        choices = ("check", "elsewhere", "ask")
        action = force if i == 0 and force else decide(obs, choices)
        reply = None
        if action == "ask":
            reply = exchange(
                box,
                world,
                "Did you see this item there?",
                "Yes." if seen else "No.",
                KITCHEN,
            )
            first = visited if reply == "Yes." else elsewhere
        else:
            first = visited if action == "check" else elsewhere
        world.perform({0: [walk(first)], 1: [move(f"pickup{i}", KITCHEN)]})
        found = dish.location == first
        second = None
        if not found:
            second = decide(
                dict(obs, inspected_empty=first), ("continue", "ask", "finish")
            )
            if second == "ask":
                reply = exchange(
                    box,
                    world,
                    "Did you see the item in your room?",
                    "Yes." if seen else "No.",
                    KITCHEN,
                )
            if second in ("continue", "ask"):
                world.perform(
                    {0: [walk(dish.location)]}
                )  # Only the other candidate room remains.
                found = True
        if found:
            world.perform({0: [move(dish.name, KITCHEN)]})
        row["decisions"].append(
            dict(
                view=obs,
                choice=action,
                reply=reply,
                second=second,
                duplicate_trips=int(
                    first == visited
                    or (second in ("continue", "ask") and first != visited)
                ),
                found=found,
                seen_on_human_visit=seen if found or reply else None,
                steps=world.steps - start,
            )
        )
    return world.result()
