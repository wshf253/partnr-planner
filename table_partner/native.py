"""Generate CollaborationEpisode data and execute the protocol with real PARTNR skills."""
from collections import deque
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import random

from .scenario import Day, Dish, DINING, KITCHEN, SIDE, SCENE, make_day


def select_surfaces(regions, surfaces, faucets, separate_rooms=False, kitchen_sink=False):
    """Bind the three logical table roles and a distinct faucet to usable surfaces."""
    for faucet in sorted(faucets & surfaces):
        if kitchen_sink and not any(room.startswith("kitchen_") and faucet in names
                                    for room, names in regions.items()):
            continue
        def candidates(prefixes):
            return sorted({name for room, names in regions.items()
                           if room.startswith(prefixes) for name in names
                           if name in surfaces and name != faucet
                           and name.startswith(("table_", "counter_", "coffee_table_"))})
        for kitchen in candidates(("kitchen_",)):
            for dining in candidates(("living_room_", "dining_room_")):
                side_rooms = ("living_room_", "dining_room_", "office_", "bedroom_") if separate_rooms else (
                    "living_room_", "dining_room_", "office_", "kitchen_")
                for side in candidates(side_rooms):
                    if separate_rooms and any(dining in names and side in names for names in regions.values()):
                        continue
                    if len({kitchen, dining, side}) == 3:
                        return {KITCHEN: kitchen, DINING: dining, SIDE: side}, faucet
    return None


def choose_water_scene(generator, root, separate_rooms=False, kitchen_sink=False):
    from habitat_llm.utils.sim import get_faucet_points, get_receptacle_dict

    suffix = ".scene_instance.json"
    installed = sorted({p.name[:-len(suffix)] for p in root.rglob("*" + suffix)})
    for scene in dict.fromkeys([SCENE, *installed]):
        generator.initialize_fresh_scene(scene)
        sim, meta = generator.sim, generator.metadata_interface
        holders = get_receptacle_dict(sim, meta.receptacles)
        surfaces = {name for name, handle in meta.recobj_semname_to_handle.items()
                    if holders.get(handle, {}).get("on")}
        faucets = {meta.recobj_handle_to_semname[h] for h, pts in get_faucet_points(sim).items()
                   if pts and h in meta.recobj_handle_to_semname}
        selection = select_surfaces(meta.get_region_rec_contents(sim), surfaces, faucets, separate_rooms, kitchen_sink)
        if selection:
            roles, faucet = selection
            print(f"Using water source {faucet} in scene {scene}; surfaces {roles}", flush=True)
            return scene, roles, faucet
    raise RuntimeError(f"No installed HSSD scene with a placeable faucet and three task surfaces in {root}")


def replay_handle_mismatch(sampled, live_handles):
    """Replay adds saved objects in order, after the scene's existing instances."""
    occupied = set(live_handles) - set(sampled)
    for handle in sampled:
        stem, sep, suffix = handle.rpartition(":")
        if not sep or not suffix.isdecimal():
            return f"unexpected instance handle {handle}"
        number = 0
        while f"{stem}:{number:04d}" in occupied:
            number += 1
        expected = f"{stem}:{number:04d}"
        if expected != handle:
            return f"sampled {handle}, replay expects {expected}"
        occupied.add(expected)
    return None


def generate(path, days, seed, day_factory=make_day, protocol=None):
    import numpy as np
    from dataset_generation.benchmark_generation.generate_episodes import (
        default_gen_config, default_metadata_dict, generate_episode,
        initialize_generator, save_ep_dataset,
    )
    from habitat_llm.agent.env.evaluation.evaluation_functions import (
        EvaluationProposition, EvaluationPropositionDependency, TemporalConstraint,
        TerminalSatisfactionConstraint,
    )

    random.seed(seed)
    np.random.seed(seed)
    generator = initialize_generator(dict(default_gen_config), default_metadata_dict)
    roles = {name: name for name in (DINING, KITCHEN, SIDE)}
    scene, faucet = SCENE, None
    staged_layout = getattr(protocol, "layout", None)
    if protocol and not staged_layout:
        scene, roles, faucet = choose_water_scene(generator, Path(default_gen_config["scene_dataset"]).parent, protocol.name in ("routes", "robot_first", "partner_dialog", "ask_or_act", "cleanup_allocation", "parallel_cleanup"),
                                                  kitchen_sink=protocol.name in ("cleanup_allocation", "parallel_cleanup"))
    episodes = []
    for index in range(days):
        day = day_factory(index, seed)
        if staged_layout:
            scene, roles, layout_info = staged_layout(generator, Path(default_gen_config["scene_dataset"]).parent, index, seed)
        proposal = dict(
            scene_id=scene, episode_id=str(index),
            instruction="Set all plates and clean cups on the dining table, washing dirty cups first. "
                        "Afterwards clear every dish to the kitchen table.",
            initial_state=[dict(number=1, object_classes=[d.kind], furniture_names=[roles[d.location]],
                                object_states={"is_clean": d.clean}) for d in day.dishes],
        )
        if protocol:
            proposal["instruction"] = (protocol.instruction_for(day) if hasattr(protocol, "instruction_for")
                                       else protocol.instruction)
            for item, dish in zip(proposal["initial_state"], day.dishes):
                item["object_states"] = protocol.initial_states(dish)
        for _ in range(5):
            ep, details = generate_episode(generator, proposal)
            if ep is not None:
                mismatch = replay_handle_mismatch(
                    [obj.handle for obj in generator.ep_sampled_objects],
                    generator.sim.get_rigid_object_manager().get_object_handles(),
                )
                if mismatch is None:
                    break
                ep, details = None, mismatch
        if ep is None:
            raise RuntimeError(f"Cannot place dishes on day {index + 1}: {details}")
        objects = generator.ep_sampled_objects
        if len(objects) != len(day.dishes):
            raise RuntimeError("Generated dish count differs from proposal")
        handles = {d.name: obj.handle for d, obj in zip(day.dishes, objects)}
        furniture = generator.metadata_interface.recobj_semname_to_handle
        tables = {name: furniture[roles[name]] for name in {DINING, KITCHEN, *(d.location for d in day.dishes)}}
        ep.episode_id = str(index)
        ep.instruction = proposal["instruction"]
        ep.info["table_partner"] = dict(day=asdict(day), objects=handles, tables=tables)
        if protocol:
            ep.info["table_partner"]["protocol"] = protocol.name
            if faucet:
                ep.info["table_partner"]["faucet_handle"] = furniture[faucet]
            if staged_layout:
                ep.info["table_partner"]["layout"] = layout_info
                tables.update({role: furniture[name] for role, name in roles.items()})
            goals = []
            for d in day.dishes:
                obj = {"object_handles": [handles[d.name]]}
                goals.append(EvaluationProposition("is_on_top", dict(
                    **obj, receptacle_handles=[tables[protocol.target(d)]])))
                for state in protocol.goal_states(d):
                    goals.append(EvaluationProposition(state, obj.copy()))
            ep.evaluation_propositions = goals
            ep.evaluation_constraints = [TerminalSatisfactionConstraint(list(range(len(goals))))]
            episodes.append(ep)
            continue
        # Use a separate predicate per object, including dishes already at either table.
        # The runner independently checks the whole table at the meal boundary.
        ep.evaluation_propositions = [
            EvaluationProposition("is_on_top", dict(
                object_handles=[handle], receptacle_handles=[tables[DINING]]))
            for handle in handles.values()
        ]
        clean_indices = []
        for d in day.dishes:
            if d.kind == "cup":
                clean_indices.append(len(ep.evaluation_propositions))
                ep.evaluation_propositions.append(EvaluationProposition(
                    "is_clean", {"object_handles": [handles[d.name]]}))
        prepared = list(range(len(ep.evaluation_propositions)))
        cleared = []
        for handle in handles.values():
            cleared.append(len(ep.evaluation_propositions))
            ep.evaluation_propositions.append(EvaluationProposition("is_on_top", dict(
                object_handles=[handle], receptacle_handles=[tables[KITCHEN]])))
        ep.evaluation_proposition_dependencies = [
            EvaluationPropositionDependency(cleared.copy(), prepared, "after_satisfied")]
        ep.evaluation_constraints = [
            TemporalConstraint([(i, j) for i in prepared for j in cleared]),
            TerminalSatisfactionConstraint(clean_indices + cleared)]
        episodes.append(ep)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "episodes.json.gz"
        save_ep_dataset(episodes, str(target))
        target.replace(path)


class HabitatSession:
    step_observer = None

    def __init__(self, path, seed):
        from habitat_llm.agent.env import (
            CollaborationDatasetV0, EnvironmentInterface, register_actions, register_measures,
            register_sensors, remove_visual_sensors,
        )
        from habitat_llm.planner.planner import Planner
        from habitat_llm.utils.core import get_config, setup_config
        from habitat_llm.utils.sim import init_agents
        from omegaconf import open_dict

        from habitat.config.default_structured_configs import HabitatConfigPlugin, register_hydra_plugin
        from habitat_baselines.config.default_structured_configs import HabitatBaselinesConfigPlugin

        register_hydra_plugin(HabitatConfigPlugin)
        register_hydra_plugin(HabitatBaselinesConfigPlugin)
        cfg = get_config("examples/skill_runner_default_config")
        with open_dict(cfg.habitat.dataset):
            cfg.habitat.dataset.metadata = {"metadata_folder": "data/hssd-hab/metadata"}
            cfg.habitat.dataset.data_path = str(path.resolve())
        cfg.evaluation.save_video = False
        cfg = setup_config(cfg, seed)
        remove_visual_sensors(cfg)
        register_sensors(cfg)
        register_actions(cfg)
        register_measures(cfg)
        dataset = CollaborationDatasetV0(cfg.habitat.dataset)
        self.episodes = dataset.episodes
        self.env = EnvironmentInterface(cfg, dataset=dataset)
        self.skills = Planner({}, self.env)
        self.skills.agents = init_agents(cfg.evaluation.agents, self.env)

    def start(self, index):
        ep = self.episodes[index]
        self.env.reset_environment(episode_id=ep.episode_id)
        if self.env.sim.ep_info.episode_id != ep.episode_id:
            raise RuntimeError(f"Habitat failed to select episode {ep.episode_id}")
        for agent in self.skills.agents:
            agent.reset()
        meta = ep.info["table_partner"]
        spec = meta["day"]
        day = Day(spec["index"], [Dish(**d) for d in spec["dishes"]], spec["deadline"], spec["probe"])
        self.objects = meta["objects"]
        self.tables = meta["tables"]
        graph = self.env.world_graph[1]
        self.names = {k: graph.get_node_from_sim_handle(v).name
                      for k, v in {**self.objects, **self.tables}.items()}
        faucets = sorted((f for f in graph.get_all_furnitures()
                          if "faucet" in f.properties.get("components", [])), key=lambda f: f.name)
        expected = meta.get("faucet_handle")
        self.faucet = next((f.name for f in faucets if expected is None or f.sim_handle == expected), None)
        protocol = meta.get("protocol")
        if self.faucet is None and (protocol == "coffee" or any(not d.clean for d in day.dishes)):
            raise RuntimeError(f"No usable faucet in episode {ep.episode_id} of {ep.scene_id}. "
                               "Regenerate the dataset with the current scene selector.")
        self.obs = self.env.get_observations()
        self.steps = 0
        self.clean_retries = []
        self.step_observer = None
        for d in day.dishes:
            self.check_placement(d, d.location, d.clean)
        return day

    def check_placement(self, dish, target, clean):
        from habitat_llm.agent.env.evaluation.predicate_wrappers import SimBasedPredicates
        handle = self.objects[dish.name]
        sim = self.env.sim
        on_table = SimBasedPredicates.is_on_top(sim, [handle], [self.tables[target]])
        if not on_table.is_satisfied:
            raise RuntimeError(f"{dish.name} is not on {target} at step {self.steps}")
        if dish.kind == "cup":
            actual = sim.object_state_machine.get_snapshot_dict(sim)["is_clean"][handle]
            if bool(actual) != clean:
                raise RuntimeError(f"Unexpected cleanliness of {dish.name} at step {self.steps}")

    def execute(self, jobs, target):
        queues = {}
        for agent, dish in jobs.items():
            name = self.names[dish.name]
            dest = self.names[target]
            queue = deque()
            if not dish.clean:
                if agent != 1:
                    raise ValueError("Only the human can wash a cup")
                queue.extend([("Rearrange", f"{name},on,{self.faucet},none,none", None),
                              ("Clean", name, None)])
            queue.append(("Rearrange", f"{name},on,{dest},none,none", None))
            queues[agent] = queue
        self.run_queues(queues)
        for dish in jobs.values():
            self.check_placement(dish, target, True)

    def run_queues(self, queues, *, retry_clean_at_faucet=False, recover_staged_cups=False):
        # Each agent advances its own skill queue when that skill returns.
        # The other agent may still be navigating.
        busy = {0: 0, 1: 0}
        handed_off = set()
        for _ in range(6000):
            for q in queues.values():
                if q and q[0][0] == "Handoff":
                    handed_off.add(q.popleft()[1])
            for q in queues.values():
                if q and q[0][0] == "AwaitHandoff" and q[0][1] in handed_off:
                    q.popleft()
            actions = {agent: q[0] for agent, q in queues.items() if q and q[0][0] != "AwaitHandoff"}
            if not actions and any(queues.values()):
                raise RuntimeError("Missing producer for a queued handoff")
            if not actions:
                break
            low, responses = self.skills.process_high_level_actions(actions, self.obs)
            for agent, response in responses.items():
                if response:
                    if response.strip() != "Successful execution!":
                        reach_failure = ("Agent too far from object to clean" in response
                                         or "agent is not near faucet" in response)
                        if (retry_clean_at_faucet and agent == 1 and actions[agent][0] == "Clean"
                                and reach_failure):
                            cup = actions[agent][1]
                            attempts = sum(r.get("cup") == cup for r in self.clean_retries)
                            recovery = []
                            if not self.clean_retries or (recover_staged_cups and attempts == 0):
                                recovery = [("Navigate", self.faucet, None)]
                            elif recover_staged_cups and attempts == 1:
                                recovery = [("Navigate", cup, None)]
                            elif recover_staged_cups and attempts == 2:
                                recovery = [("Rearrange", f"{cup},on,{self.faucet},none,none", None),
                                            ("Navigate", cup, None)]
                            if recovery:
                                self.clean_retries.append(dict(step=self.steps, cup=cup,
                                                               error=response.strip(), actions=recovery))
                                queues[agent].extendleft(reversed(recovery))
                                continue
                        raise RuntimeError(f"step {self.steps}, agent {agent}, {actions[agent]}: {response}")
                    queues[agent].popleft()
            if low:
                obs, _, done, _ = self.env.step(low)
                self.obs = self.env.parse_observations(obs)
                self.steps += 1
                if self.step_observer is not None:
                    self.step_observer()
                for agent in actions:
                    busy[agent] += 1
                if done:
                    raise RuntimeError(f"Habitat episode ended at step {self.steps}")
            elif not any(responses.values()):
                raise RuntimeError("PARTNR skills returned no action and no response")
        else:
            raise RuntimeError("Concurrent assignment exceeded its skill budget")
        return busy

    def verify_ready(self, day):
        for dish in day.dishes:
            self.check_placement(dish, DINING, True)

    def score(self, day):
        return float(self.env.env.env.env._env.get_metrics()["task_state_success"])

    def close(self):
        self.env.env.close()
