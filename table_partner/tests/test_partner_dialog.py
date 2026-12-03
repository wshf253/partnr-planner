import unittest

from table_partner.dialog import ASK, REQUEST, DialogRoutine, Mailbox, rollout
from table_partner.routines import World


def episode(partner, opening):
    routine = DialogRoutine()
    world = World(routine.day(3, 17), routine, None)
    return rollout(world, partner, [], "reference", True, opening)


class DialogTest(unittest.TestCase):
    def test_delivery_and_reset(self):
        box = Mailbox()
        box.send(1, "Talk[Please clear it (first).]", 10)
        self.assertEqual(box.receive(1, 12), [])
        self.assertEqual(box.receive(0, 15), ["Please clear it (first)."])
        self.assertEqual(box.receive(0, 16), [])
        self.assertEqual(box.events[0]["delivered_step"], 15)
        self.assertEqual(Mailbox().receive(0, 16), [])

    def test_request_changes_both_agents_physical_actions(self):
        ask = episode("destination", ASK)
        request = episode("destination", REQUEST["supply"])
        for row in (ask, request):
            self.assertTrue(row["success"])
            self.assertEqual([e["recipient"] for e in row["messages"]], [1, 0])
            self.assertTrue(all(e["delivered_step"] is not None for e in row["messages"]))
        for agent in (0, 1):
            self.assertNotEqual(ask["trace"][0]["actions"][agent],
                                request["trace"][0]["actions"][agent])
        self.assertEqual(ask["human_first_role"], "clear")
        self.assertEqual(request["human_first_role"], "supply")

    def test_busy_recipient_consumes_handoff_after_its_queue(self):
        row = episode("room", "supply")
        event, = row["messages"]
        self.assertGreater(event["delivered_step"], event["sent_step"])
        self.assertEqual(set(row["trace"][-1]["actions"]), {0})
