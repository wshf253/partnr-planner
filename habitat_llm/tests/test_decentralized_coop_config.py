#!/usr/bin/env python3
"""baselines/decentralized_coop composes as plan W3 says, and the upstream baseline is unchanged.

Needs the PARTNR environment (habitat-lab's config plugins and PARTNR's registered action
configs); skipped elsewhere. No simulator is created.
"""

import pytest

pytest.importorskip("habitat_sim", reason="needs the PARTNR environment")

from habitat.config.default_structured_configs import (  # noqa: E402
    HabitatConfigPlugin,
    register_hydra_plugin,
)
from habitat_baselines.config.default_structured_configs import (  # noqa: E402
    HabitatBaselinesConfigPlugin,
)
from omegaconf import OmegaConf  # noqa: E402

import habitat_llm.agent.env  # noqa: E402,F401  (registers PARTNR's action configs)
from habitat_llm.utils.core import get_config  # noqa: E402

register_hydra_plugin(HabitatConfigPlugin)
register_hydra_plugin(HabitatBaselinesConfigPlugin)

AGENTS = {"agent_0": ("ego", 0, "ICRL_LLM_BASE_URL"), "agent_1": ("partner", 1, "ICRL_PARTNER_BASE_URL")}
ADAPTER = "habitat_llm.llm.coop_backend.CoopBackendLLM"


def plan_config(cfg, agent):
    return cfg.evaluation.agents[agent].planner.plan_config


def test_decentralized_coop_composes():
    cfg = get_config("baselines/decentralized_coop")
    assert cfg.evaluation.type == "decentralized"
    for agent, (role, uid, base_url_env) in AGENTS.items():
        pc = plan_config(cfg, agent)
        assert cfg.evaluation.agents[agent].planner._target_ == "habitat_llm.planner.ZeroShotReactPlanner"
        assert pc.llm.llm._target_ == ADAPTER
        assert (pc.llm.role, pc.llm.agent_uid) == (role, uid)
        assert pc.llm.backend.base_url_env == base_url_env
        # The grammar path is off and the rlm inference mode is gone.
        assert pc.constrained_generation is False
        assert "inference_mode" not in pc.llm
        assert pc.replanning_threshold == 50 and pc.objects_response is True
    assert cfg.agent_asymmetry is True and cfg.world_model.partial_obs is True
    assert cfg.evaluation.save_video is False and cfg.evaluation.log_detailed_traces is True
    assert cfg.evaluation.count_failures is True and cfg.evaluation.write_run_info is True
    assert cfg.habitat.dataset.data_path == "data/datasets/partnr_episodes/v0_0/val_mini.json.gz"


def test_api_ego_replaces_the_whole_backend_spec():
    path = "evaluation.agents.agent_0.planner.plan_config.llm.backend"
    cfg = get_config(
        "baselines/decentralized_coop",
        overrides=[f"~{path}", f"+{path}={{ref: astra, json_mode: false}}"],
    )
    assert OmegaConf.to_container(plan_config(cfg, "agent_0").llm.backend) == {"ref": "astra", "json_mode": False}
    assert plan_config(cfg, "agent_1").llm.backend.type == "openai_compat"


def test_upstream_decentralized_baseline_is_unchanged():
    cfg = get_config("baselines/decentralized_zero_shot_react_summary")
    for agent in AGENTS:
        pc = plan_config(cfg, agent)
        assert pc.constrained_generation is True
        assert pc.llm.inference_mode == "rlm"
        assert pc.llm.llm._target_ != ADAPTER
    assert "count_failures" not in cfg.evaluation and "write_run_info" not in cfg.evaluation
