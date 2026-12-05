import unittest
from table_partner.routines import World
from table_partner.run_two_rooms import memory, observation_record
from table_partner.two_rooms import TwoRooms, delivery, search


def episode(scenario, profile, seed=17, opening="ask", sort="follow_plan", day=3):
    routine = TwoRooms(scenario)
    world = World(routine.day(day, seed), routine, None)
    row = dict(partner=profile, seed=seed, route_m=8, decisions=[])

    def choose(view, actions):
        if "continue" in actions:
            return "continue"
        if "follow_plan" in actions:
            return sort
        return opening

    result = (delivery if scenario == "delivery" else search)(
        world, row, choose, None, seed
    )
    return world, row, result


class TwoRoomTest(unittest.TestCase):
    def test_paired_first_view_and_binding_reallocation(self):
        for profile in ("area", "relay"):
            world, row, result = episode("delivery", profile, sort="take_other")
            self.assertTrue(result["success"])
            self.assertGreater(len(row["decisions"]), 1)
            self.assertTrue(
                all(d["outcome"] == "person delivered" for d in row["decisions"])
            )
            for e in row["messages"]:
                self.assertIsNotNone(e["delivered_step"])
            self.assertLessEqual(max(world.busy.values()), world.steps)
        a = episode("delivery", "area")[1]
        b = episode("delivery", "relay")[1]
        self.assertEqual(a["first_view"], b["first_view"])
        self.assertEqual(a["decision_state"], b["decision_state"])
        self.assertEqual([e["recipient"] for e in a["messages"]], [1, 0] * 2)

    def test_silence_does_not_determine_location(self):
        evidence = set()
        for seed in range(50):
            _, r, result = episode("search", "reporter", seed, opening="check")
            self.assertTrue(result["success"])
            for d in r["decisions"]:
                self.assertNotIn("seen", d["view"])
                if not d["view"]["report"]:
                    evidence.add(d["seen_on_human_visit"])
        self.assertEqual(evidence, {True, False})

    def test_generic_summary_is_partner_independent(self):
        samples = []
        for profile in ("area", "relay"):
            samples.append(
                [
                    observation_record("delivery", d)
                    for d in episode("delivery", profile)[1]["decisions"]
                ]
            )
        self.assertEqual(memory("generic", *samples), memory("generic", *samples[::-1]))
        self.assertEqual(
            memory("swapped_raw", *samples), memory("matched_raw", *samples[::-1])
        )
