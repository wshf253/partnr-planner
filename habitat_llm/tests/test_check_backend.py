#!/usr/bin/env python3
"""Thinking check for the PARTNR ReAct format (plan W1), against a local fake server."""

import json

import pytest

from habitat_llm.tests.coop_test_utils import FakeServer, chat_reply, light_llm_package, require_coop

coop_llm = require_coop()
light_llm_package()
from habitat_llm.llm import check_backend  # noqa: E402

REACT = "Thought: The cup is in the living room.\nNavigate[living_room_1]\nAssigned!"


def thinking_off_only(body):
    """Like Qwen on vLLM: only enable_thinking=false turns thinking off."""
    kwargs = body.get("chat_template_kwargs", {})
    if kwargs == {"enable_thinking": False}:
        return chat_reply(REACT)
    if kwargs.get("reasoning_effort") == "none":
        return 400, {"error": "reasoning_effort none is not supported"}
    return chat_reply(REACT, reasoning="Let me think about the cup.")


@pytest.fixture
def ego_env(monkeypatch):
    def use(url, model="qwen3.8-27b"):
        monkeypatch.setenv("ICRL_LLM_BASE_URL", url)
        monkeypatch.setenv("ICRL_LLM_MODEL", model)
        monkeypatch.delenv("ICRL_LLM_API_KEY", raising=False)

    return use


@pytest.mark.parametrize(
    "text,ok",
    [
        (REACT, True),
        ("Thought: done.\nDone[]\nAssigned!", True),
        ("Thought: place it.\nPlace[cup_0, on, table_0, none, none]", True),
        ("Thought: I will navigate to the kitchen.", False),
        ('{"action": "Navigate[kitchen_1]"}', False),
        # An action after the stop word is not part of the reply.
        ("Thought: hm\nAssigned!\nNavigate[kitchen_1]", False),
    ],
)
def test_action_line(text, ok):
    assert check_backend.has_action_line(text) is ok


def test_specs_use_the_role_variables():
    assert check_backend.backend_spec("ego")["base_url_env"] == "ICRL_LLM_BASE_URL"
    assert check_backend.backend_spec("partner")["model_env"] == "ICRL_PARTNER_MODEL"
    for role in ("ego", "partner"):
        assert check_backend.backend_spec(role)["json_mode"] is False


def test_pick_prints_first_passing_candidate(tmp_path, capsys, ego_env):
    report = tmp_path / "check.jsonl"
    with FakeServer(thinking_off_only) as server:
        ego_env(server.url)
        assert check_backend.main(["--role", "ego", "--pick", "--report", str(report)]) == 0
    assert json.loads(capsys.readouterr().out) == {"enable_thinking": False}

    rows = [json.loads(line) for line in report.read_text().splitlines()]
    assert [r["passes"] for r in rows[:-1]] == [True, False, False]
    assert rows[1]["error"].startswith("HTTP 400")
    assert rows[-1]["thinking"] is True and "sanity" in rows[-1]["note"]
    # Plain-text replies: no JSON response format; candidates in coop's order, then thinking ON.
    bodies = [body for _path, _headers, body in server.requests]
    assert all("response_format" not in b for b in bodies)
    assert [b["chat_template_kwargs"] for b in bodies] == list(check_backend.import_coop()[1]) + [
        {"enable_thinking": True}
    ]
    assert bodies[0]["messages"][0]["role"] == "system"
    assert "Assigned!" in bodies[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "reply",
    [
        lambda body: chat_reply(REACT, reasoning="thinking anyway"),
        lambda body: chat_reply("Thought: I am not sure what to do."),
        lambda body: chat_reply("Thought: let me write a very long", finish_reason="length"),
    ],
    ids=["thinking", "no-action", "length"],
)
def test_no_passing_candidate_fails(reply, capsys, ego_env):
    with FakeServer(reply) as server:
        ego_env(server.url)
        assert check_backend.main(["--pick"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No candidate" in captured.err


def test_model_not_served(ego_env):
    with FakeServer(thinking_off_only, models=["other"]) as server:
        ego_env(server.url, model="qwen3.8-27b")
        with pytest.raises(SystemExit, match="not served"):
            check_backend.main(["--pick"])
