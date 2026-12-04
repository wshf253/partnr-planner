import unittest
from unittest.mock import patch

from table_partner.ask_or_act import OPENINGS, WaitRoutine, rollout
from table_partner.routines import World


def trial(workload, forced=None, partner="room"):
    routine = WaitRoutine()
    world = World(routine.day(3, 17), routine, None)
    row = {}
    rollout(world, partner, workload, [], "qwen", forced, row)
    return row


class AskOrActTest(unittest.TestCase):
    def test_wait_is_physical_and_agreement_is_binding(self):
        for partner in ("room", "destination"):
            waits = []
            for workload in ("short", "long"):
                with patch("table_partner.ask_or_act.choose_qwen", return_value="ask") as decide:
                    r = trial(workload, partner=partner)
                self.assertEqual(decide.call_count, 1)
                obs, _, choices = decide.call_args.args
                self.assertEqual(choices, OPENINGS)
                self.assertNotIn("partner", obs)
                self.assertTrue(r["success"])
                question, answer = r["messages"]
                self.assertEqual(question["sent_step"], r["setup_steps"])
                self.assertEqual(question["delivered_step"], answer["sent_step"])
                self.assertEqual(answer["delivered_step"] - question["sent_step"], r["wait_steps"])
                wait_phase = next(t for t in r["trace"] if t["end"] == answer["sent_step"])
                self.assertEqual(set(wait_phase["actions"]), {1})
                self.assertEqual(r["steps"], r["simulator_steps"] - r["setup_steps"])
                self.assertFalse(r["redirected"])
                waits.append(r["wait_steps"])
            self.assertGreater(waits[0], 0)
            self.assertGreater(waits[1], waits[0])

    def test_direct_starts_during_prep(self):
        for workload in ("short", "long"):
            for role in ("supply", "clear"):
                r = trial(workload, role)
                self.assertTrue(r["success"])
                self.assertEqual(r["wait_steps"], 0)
                self.assertFalse(r["messages"])
                phase = next(t for t in r["trace"] if t["end"] > r["setup_steps"])
                self.assertEqual(phase["actions"][0][0][0], "Rearrange")
                self.assertTrue(any(name == "prep" for _, name, _ in phase["actions"][1]))
                self.assertEqual(r["redirected"], role == r["human_intent"])
