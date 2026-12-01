import unittest

from .routines import Routine, World, cleanup, coffee


class RoutineTests(unittest.TestCase):
    def world(self, name, index):
        routine = Routine(name)
        return World(routine.day(index, 17), routine, None)

    def test_coffee_choices_cross_on_toy_layout(self):
        for profile, faster in (("batch", "mug1"), ("nearest", "can")):
            rows = {choice: coffee(self.world("coffee", 0), profile, choice)
                    for choice in ("can", "mug1")}
            self.assertTrue(all(row["success"] for row in rows.values()))
            self.assertEqual(min(rows, key=lambda c: rows[c]["steps"]), faster)

    def test_support_responses_disambiguate_rules(self):
        for profile, expected in (("load", ["cup", "plate", "cup"]),
                                  ("washing", ["cup", "cup", "plate"]),
                                  ("both", ["cup", "plate", "plate"])):
            rows = [cleanup(self.world("cleanup", i), profile, [], "reference", True)
                    for i in range(3)]
            self.assertTrue(all(row["success"] for row in rows))
            self.assertEqual([row["evidence"]["human_next"] for row in rows], expected)
