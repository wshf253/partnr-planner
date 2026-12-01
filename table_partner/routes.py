"""Two pickup rooms; each allocation is committed before observing partner motion."""
from .qwen import choose_qwen
from .scenario import Day, Dish, DINING, SIDE, KITCHEN

KINDS = ("plate", "cup")


def route_day(index, rng):
    # Training: joint signal, dirty only, load only. Evaluation layouts are independent.
    rounds = (3, 2, 3, 3, 2, 3, 2)[index]
    dirty = ((1,1,1), (1,1), (0,0,0), (0,1,0), (1,0), (1,1,1), (0,0))[index]
    sources = [DINING, SIDE]
    rng.shuffle(sources)
    dishes = []
    for i in range(rounds):
        dishes.extend((Dish(f"p{i}", "plate", sources[0], True),
                       Dish(f"c{i}", "cup", sources[1], not dirty[i])))
    return Day(index, dishes, 0, index < 3)


def routes(world, profile, history, policy, support):
    observations = []
    decisions = []
    rounds = len(world.day.dishes) // 2
    for i in range(rounds):
        names = {"plate": f"p{i}", "cup": f"c{i}"}
        dirty = not world.objects[names["cup"]].clean
        context = dict(large_meal=rounds >= 3, dirty_cup=dirty)
        view = dict(context, previous_days=history, observed_today=list(observations),
                    distance={kind: round(world.distance(0, name), 2) for kind,name in names.items()})
        predicted = None
        if support:
            choice = KINDS[i % 2]
        elif policy in KINDS:
            choice = policy
        elif policy == "qwen":
            predicted = choose_qwen(view, 'Predict which item the person will collect first. '
                                    'Return JSON with decision equal to plate or cup.', KINDS)
            choice = choose_qwen(dict(view, predicted_partner=predicted),
                                 'Choose your first pickup to minimize team completion time. '
                                 'The two objects are in different rooms. You depart simultaneously. '
                                 'If you approach the same item the person takes it and you must collect '
                                 'the other one. Return JSON with decision equal to plate or cup.', KINDS)
        else:
            examples = [e for day in history for e in day] + observations
            matches = [e for e in examples if all(e[k] == v for k,v in context.items())]
            predicted = matches[-1]["human"] if matches else "plate"
            choice = "cup" if predicted == "plate" else "plate"
        prefer_cup = {"load": context["large_meal"], "washing": dirty,
                      "both": context["large_meal"] and dirty}[profile]
        human = "cup" if prefer_cup else "plate"
        other = "cup" if human == "plate" else "plate"
        start = world.steps
        world.perform({0: [("Navigate", names[choice], None)], 1: [("Navigate", names[human], None)]})
        # Move both pieces to the kitchen. Dirty cups are washed there by the human.
        world.perform({0: [("Rearrange", names[other], KITCHEN)],
                       1: [("Rearrange", names[human], KITCHEN)]})
        if dirty:
            world.perform({1: world.move(1, names["cup"])})
        observations.append(dict(context, human=human))
        decisions.append(dict(context, predicted=predicted, human=human, choice=choice,
                              redirected=choice == human, steps=world.steps-start))
    return dict(world.result(), observations=observations, decisions=decisions)
