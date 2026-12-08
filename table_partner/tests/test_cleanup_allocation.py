import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from table_partner.cleanup_allocation import ACTIONS, PARTNERS, isolated_trial, observe_carry, read_rows, run, summarize


class CleanupAllocationTests(unittest.TestCase):
    def test_rollout_worker_round_trip_and_pairing(self):
        request = dict(row=dict(seed=31, day=5, backend="symbolic", partner=PARTNERS[0]),
                       dataset="unused", memory=[], first=ACTIONS[0], expected_start=None)
        first = isolated_trial(request)
        self.assertTrue(first["success"])
        request.update(expected_start=first["start"], first=ACTIONS[1])
        self.assertTrue(isolated_trial(request)["success"])
        request["expected_start"] = {}
        self.assertIn("Unmatched poses", isolated_trial(request)["error"])

    def test_parallel_batch_completion(self):
        from table_partner.cleanup_allocation import PARALLEL, execute_trial
        for partner in PARTNERS:
            for action in ACTIONS:
                row = execute_trial(dict(protocol=PARALLEL, seed=31, day=5, backend="symbolic",
                                         partner=partner), "", [], action, None)
                self.assertTrue(row["success"])
                self.assertEqual(row["observation"]["table"]["dirty_table_cups"], 2)
                self.assertGreater(row["concurrent_steps"], 0)
                self.assertLessEqual(row["concurrent_steps"], row["completion_steps"])

    def test_parallel_clean_recovery_has_a_budget_per_cup(self):
        from collections import deque
        from unittest.mock import Mock
        from table_partner.native import HabitatSession
        session = HabitatSession.__new__(HabitatSession)
        session.steps, session.obs, session.faucet = 0, {}, "sink"
        session.clean_retries = []
        session.env = Mock()
        session.env.step.return_value = ({}, 0, False, {})
        session.skills = Mock()
        def step(actions, obs):
            skill, cup, _ = actions[1]
            attempts = sum(r["cup"] == cup for r in session.clean_retries)
            ok = skill != "Clean" or (cup == "first" and attempts == 1)
            return {1: 1}, {1: "Successful execution!" if ok else "Agent too far from object to clean: Distance None"}
        session.skills.process_high_level_actions.side_effect = step
        queue = deque([("Clean", "first", None), ("Clean", "second", None)])
        with self.assertRaisesRegex(RuntimeError, "Distance None"):
            session.run_queues({1: queue}, retry_clean_at_faucet=True, recover_staged_cups=True)
        self.assertEqual([r["cup"] for r in session.clean_retries], ["first"] + ["second"]*3)

    def test_native_wait_only_blocks_consumer(self):
        from collections import deque
        from unittest.mock import Mock
        from table_partner.native import HabitatSession
        session = HabitatSession.__new__(HabitatSession)
        session.steps, session.obs = 0, {}
        session.env = Mock()
        session.env.step.return_value = ({}, 0, False, {})
        session.skills = Mock()
        calls = []
        def step(actions, obs):
            calls.append({a: skill[0] for a, skill in actions.items()})
            return dict(actions), {a: "Successful execution!" for a in actions}
        session.skills.process_high_level_actions.side_effect = step
        def queue(*skills):
            return deque((skill, "cup", None) for skill in skills)
        busy = session.run_queues({0: queue("Navigate", "Rearrange", "Handoff", "Navigate"),
                                   1: queue("AwaitHandoff", "Clean")})
        self.assertEqual(calls, [{0: "Navigate"}, {0: "Rearrange"}, {0: "Navigate", 1: "Clean"}])
        self.assertEqual(busy, {0: 3, 1: 1})

    def test_oracle_uses_best_common_action_per_layout(self):
        rows = []
        for day, costs in enumerate((((10, 30), (40, 20)), ((12, 12), (15, 18)))):
            for partner, pair in zip(PARTNERS, costs):
                for action, steps in zip(ACTIONS, pair):
                    rows.append(dict(seed=31, day=day, partner=partner, phase="forced",
                                     condition=action, completion_steps=steps, success=True))
        summary = summarize(rows)
        self.assertEqual([r["value_steps"] for r in summary["layouts"]], [10, 0])
        rows[-1]["success"] = False
        self.assertEqual(summarize(rows)["complete_layouts"], 1)

    def test_sightings_require_local_evidence(self):
        from unittest.mock import Mock
        sim = Mock()
        sim.agents_mgr = [Mock(), Mock()]
        robot, human = sim.agents_mgr
        robot.articulated_agent.base_pos = (0, 0, 0)
        human.articulated_agent.base_pos = (1, 0, 0)
        human.grasp_mgr.is_grasped = True
        region = Mock()
        sim.semantic_scene.regions = [region]
        region.contains.side_effect = lambda pos: pos[0] == 0
        sim.get_rigid_object_manager.return_value.get_object_handle_by_id.return_value = "p"
        native = SimpleNamespace(env=SimpleNamespace(sim=sim), objects={"plate": "p", "cup": "c"})
        seen = []
        observe_carry(native, seen)
        self.assertEqual(seen, [])
        region.contains.side_effect = lambda pos: True
        observe_carry(native, seen)
        self.assertEqual(seen, ["plate"])

    def test_protocol_and_model_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root/"seed-31", seed=31, backend="symbolic",
                                   forced_only=True, forced_run=None)
            run(args)
            args.forced_only, args.forced_run, args.output = False, root, root/"eval"
            with patch("table_partner.cleanup_allocation.choose_qwen", return_value=ACTIONS[0]) as planner:
                run(args)
            self.assertEqual(planner.call_count, 24)
            rows = read_rows(args.output)
            experience = [r for r in rows if r["phase"] == "experience"]
            for partner in PARTNERS:
                actions = [r["action"] for r in experience if r["partner"] == partner]
                self.assertCountEqual(actions, list(ACTIONS)*2)
            for r in rows:
                if r["phase"] != "evaluation":
                    continue
                source = [e for e in experience if
                          (e["partner"] == r["partner"]) == (r["condition"] == "own")]
                expected = [dict(table=e["observation"]["table"], first=e["action"],
                                 sightings=e["sightings"]) for e in source]
                self.assertEqual(r["observation"]["history"], [] if r["condition"] == "none" else expected)
            self.assertEqual(summarize(rows)["all"]["own_vs_swapped"]["pairs"], 8)
