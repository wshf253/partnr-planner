import unittest
from unittest.mock import patch

from table_partner.cup_search import CupSearch, rollout
from table_partner.routines import World
from table_partner.scenario import SIDE


class CupSearchTests(unittest.TestCase):
    def test_all_search_openings(self):
        routine = CupSearch(20, 6, 12)
        for index, location in enumerate(routine.locations):
            for action in ("living_room", "study", "ask"):
                world = World(routine.day(index, 20), routine, None)
                world.places[SIDE] = -8
                row = dict(seed=20, phase="evaluation", partner="frequent")
                with patch("table_partner.cup_search.choose_qwen", return_value=action) as planner:
                    rollout(world, row, location, [], "qwen", {})
                self.assertEqual(set(planner.call_args.args[0]), {"messages", "history"})
                self.assertEqual(row["extra_room_visits"], int(action not in (location, "ask")))
                self.assertEqual(row["wait_steps"] > 0, action == "ask")
                self.assertTrue(row["success"])
                if row["volunteered"]:
                    self.assertEqual(location, "living_room")
