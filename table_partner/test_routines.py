import unittest

from .routines import Routine, World, cleanup, coffee


class RoutineTests(unittest.TestCase):
    def world(self, name, index):
        routine = Routine(name)
        return World(routine.day(index, 17), routine, None)

    def test_water_scene_requires_placeable_faucet_and_distinct_tables(self):
        from .native import select_surfaces
        regions = {"kitchen_0": ["counter_0", "counter_1"],
                   "living_room_0": ["table_3", "table_4"]}
        surfaces = {"counter_0", "counter_1", "table_3", "table_4"}
        self.assertIsNone(select_surfaces(regions, surfaces, set()))
        self.assertIsNone(select_surfaces(regions, surfaces, {"unused_sink"}))
        roles, faucet = select_surfaces(regions, surfaces, {"counter_0"})
        self.assertEqual(faucet, "counter_0")
        self.assertEqual(set(roles.values()), surfaces - {faucet})

    def test_coffee_asset_classes_and_cup_destinations(self):
        coffee_world = self.world("coffee", 0)
        self.assertCountEqual([d.kind for d in coffee_world.day.dishes],
                              ["electric_kettle", "can", "cup", "cup"])
        from .scenario import DINING, KITCHEN
        for scenario, destination in (("coffee", DINING), ("cleanup", KITCHEN)):
            world = self.world(scenario, 0)
            for dish in world.day.dishes:
                if dish.kind == "cup":
                    self.assertEqual(world.routine.target(dish), destination)

    def test_coffee_choices_cross_on_toy_layout(self):
        for profile, faster in (("batch", "cup1"), ("nearest", "can")):
            rows = {choice: coffee(self.world("coffee", 0), profile, choice)
                    for choice in ("can", "cup1")}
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
