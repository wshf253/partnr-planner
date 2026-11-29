#!/usr/bin/env python3
"""The coop backend adapter (plan W2) against a local fake OpenAI-compatible server."""

import json
import os
import sys
import time

import pytest

from habitat_llm.tests.coop_test_utils import (
    HABITAT_LLM_DIR,
    FakeServer,
    chat_reply,
    light_llm_package,
    require_coop,
)

coop_llm = require_coop()
omegaconf = pytest.importorskip("omegaconf")
light_llm_package()
from habitat_llm.llm import check_backend, coop_backend  # noqa: E402
from habitat_llm.llm.coop_backend import CoopBackendLLM, LLMCallFailed  # noqa: E402

OmegaConf = omegaconf.OmegaConf
SECRET = "sk-test-partnr-0123456789abcdef"
REACT = "Thought: The cup is in the living room.\nNavigate[living_room_1]"


def load_conf(role, **overrides):
    conf = OmegaConf.load(os.path.join(HABITAT_LLM_DIR, "conf", "llm", f"coop_{role}.yaml"))
    return OmegaConf.merge(conf, overrides)


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    """Point both roles at a fake server; returns a factory for the adapter."""
    servers = []

    def make(reply, role="ego", key=None, **overrides):
        server = FakeServer(reply).__enter__()
        servers.append(server)
        prefix = "ICRL_LLM" if role == "ego" else "ICRL_PARTNER"
        monkeypatch.setenv(f"{prefix}_BASE_URL", server.url)
        monkeypatch.setenv(f"{prefix}_MODEL", "qwen3.8-27b")
        if key:
            monkeypatch.setenv(f"{prefix}_API_KEY", key)
        else:
            monkeypatch.delenv(f"{prefix}_API_KEY", raising=False)
        overrides.setdefault("call_log_dir", str(tmp_path / "llm_calls"))
        conf = load_conf(role, backend={"max_retries": 0, "timeout_s": 2.0}, **overrides)
        return CoopBackendLLM(conf), server

    monkeypatch.setenv("COOP_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    yield make
    for server in servers:
        server.__exit__(None, None, None)
    coop_backend.set_episode(None)


def log_rows(tmp_path, uid):
    path = tmp_path / "llm_calls" / f"agent_{uid}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------------------
# configs


@pytest.mark.parametrize("role", ["ego", "partner"])
def test_configs_match_the_thinking_check(role):
    conf = load_conf(role)
    assert conf.llm._target_ == "habitat_llm.llm.coop_backend.CoopBackendLLM"
    assert conf.role == role
    assert conf.agent_uid == {"ego": 0, "partner": 1}[role]
    backend = OmegaConf.to_container(conf.backend)
    for key, value in check_backend.ROLE_ENV[role].items():
        assert backend[key] == value
    assert backend["json_mode"] is False
    assert "api_key" not in backend
    # The planner reads these from the LLM config.
    for tag in ("system_tag", "user_tag", "assistant_tag", "eot_tag"):
        assert tag in conf


# ---------------------------------------------------------------------------
# requests and replies


def test_request_shape(endpoint):
    llm, server = endpoint(lambda body: chat_reply(REACT + "\nAssigned!\nObservation: invented"))
    coop_backend.set_episode("12", run_id=0)
    reply = llm.generate("Task: move the cup.\nThought:", "Assigned!")
    assert reply == REACT + "\n"

    path, _headers, body = server.requests[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "qwen3.8-27b"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == "Task: move the cup.\nThought:"
    assert body["messages"][0]["content"].startswith("You are an expert at task planning.")
    assert body["max_tokens"] == 1024
    assert body["temperature"] == 0 and body["top_p"] == 1
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in body
    assert body["seed"] == coop_backend.call_seed("12", 0, 0)


def test_seeds_follow_episode_agent_and_call(endpoint):
    llm, server = endpoint(lambda body: chat_reply(REACT))
    coop_backend.set_episode("3")
    llm.generate("a", max_length=64)
    llm.generate("b")
    coop_backend.set_episode("4")
    llm.generate("c")
    seeds = [body["seed"] for _p, _h, body in server.requests]
    assert seeds == [coop_backend.call_seed("3", 0, 0), coop_backend.call_seed("3", 0, 1), coop_backend.call_seed("4", 0, 0)]
    assert len(set(seeds)) == 3
    assert server.requests[0][2]["max_tokens"] == 64
    # The same call in the same episode gets the same seed for the partner's uid, not the ego's.
    assert coop_backend.call_seed("3", 1, 0) != seeds[0]


@pytest.mark.parametrize(
    "text,stop,expected",
    [
        (REACT + "\nAssigned!", "Assigned!", REACT + "\n"),
        ("The cup is cup_0 <Done> extra", "<Done>", "The cup is cup_0 "),
        (REACT, None, REACT),
        ("a STOP b END c", ["END", "STOP"], "a "),
    ],
)
def test_cut_at_stop(text, stop, expected):
    assert coop_backend.cut_at_stop(text, stop) == expected


def test_length_after_the_stop_word_is_a_complete_reply(endpoint, tmp_path):
    llm, _ = endpoint(lambda body: chat_reply(REACT + "\nAssigned!\n" + "x" * 50, finish_reason="length"))
    assert llm.generate("p", "Assigned!") == REACT + "\n"
    row = log_rows(tmp_path, 0)[0]
    assert row["error_kind"] is None and row["stop_found"] is True
    assert row["chars_after_stop"] == len("Assigned!\n") + 50


# ---------------------------------------------------------------------------
# failures


def _slow(body):
    time.sleep(3)
    return chat_reply(REACT)


@pytest.mark.parametrize(
    "reply,kind",
    [
        (lambda body: chat_reply("Thought: I was cut", finish_reason="length"), "length"),
        (lambda body: chat_reply(""), "empty"),
        (lambda body: chat_reply("Assigned!"), "empty"),
        (lambda body: (500, {"error": "server exploded"}), "http"),
        (lambda body: (400, {"error": "bad request"}), "http"),
        (_slow, "timeout"),
    ],
    ids=["length", "empty", "only-stop", "http-500", "http-400", "timeout"],
)
def test_failures_raise_with_kind(endpoint, tmp_path, reply, kind):
    llm, _ = endpoint(reply, role="partner")
    coop_backend.set_episode("9")
    with pytest.raises(LLMCallFailed) as info:
        llm.generate("p", "Assigned!")
    assert info.value.kind == kind
    assert info.value.agent_uid == 1 and info.value.role == "partner"
    row = log_rows(tmp_path, 1)[0]
    assert row["error_kind"] == kind and row["episode_id"] == "9"


def test_failure_is_classified_by_the_episode_accounting(endpoint):
    from habitat_llm.examples.run_accounting import classify_exception

    llm, _ = endpoint(lambda body: chat_reply(""), role="partner")
    try:
        try:
            llm.generate("p", "Assigned!")
        except LLMCallFailed as exc:
            raise RuntimeError("planner wrapper") from exc
    except RuntimeError as outer:
        assert classify_exception(outer) == ("llm_empty", 1)


def test_budget_stop(monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.tsv"
    ledger.write_text("2.5\tearlier\n")
    monkeypatch.setenv("COOP_COST_LEDGER", str(ledger))
    monkeypatch.setenv("COOP_MAX_COST", "1.0")
    monkeypatch.setenv("COOP_LOCK_DIR", str(tmp_path / "locks"))
    with FakeServer(lambda body: chat_reply(REACT)) as server:
        conf = load_conf(
            "ego",
            backend={"type": "openai", "base_url": server.url, "model": "gpt-test", "api_key_env": "OPENAI_API_KEY"},
            call_log_dir=str(tmp_path / "llm_calls"),
        )
        llm = CoopBackendLLM(conf)
        with pytest.raises(LLMCallFailed) as info:
            llm.generate("p", "Assigned!")
    assert info.value.kind == "budget"
    assert server.requests == []
    assert log_rows(tmp_path, 0)[0]["error_kind"] == "budget"


def test_api_backend_usage_is_logged(monkeypatch, tmp_path):
    monkeypatch.setenv("COOP_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.delenv("COOP_COST_LEDGER", raising=False)

    def reply(body):
        out = chat_reply(REACT + "\nAssigned!", prompt_tokens=1000, completion_tokens=50)
        out["usage"]["prompt_tokens_details"] = {"cached_tokens": 800}
        out["usage"]["completion_tokens_details"] = {"reasoning_tokens": 30}
        out["model"] = "gpt-test-2026"
        return out

    with FakeServer(reply) as server:
        conf = load_conf(
            "ego",
            backend={"type": "openai", "base_url": server.url, "model": "gpt-test", "json_mode": False,
                     "price": None},
            call_log_dir=str(tmp_path / "llm_calls"),
        )
        llm = CoopBackendLLM(conf)
        assert llm.generate("p", "Assigned!") == REACT + "\n"
    body = server.requests[0][2]
    assert "response_format" not in body and "max_completion_tokens" in body
    row = log_rows(tmp_path, 0)[0]
    assert (row["prompt_tokens"], row["cached_tokens"], row["reasoning_tokens"]) == (1000, 800, 30)
    assert row["served_model"] == "gpt-test-2026"


def test_grammar_and_non_text_prompts_are_rejected(endpoint):
    llm, server = endpoint(lambda body: chat_reply(REACT))
    with pytest.raises(ValueError, match="constrained_generation=False"):
        llm.generate("p", "Assigned!", generation_args={"grammar_definition": "root ::= x"})
    with pytest.raises(TypeError):
        llm.generate([("user", "p")])
    assert server.requests == []


def test_registry_ref_merged_into_the_local_spec_is_refused():
    # What a Hydra '++...backend={ref: astra}' override produces: a merge, not a replacement.
    merged = load_conf("ego", backend={"ref": "astra", "json_mode": False}, call_log_dir=None)
    with pytest.raises(ValueError, match="Replace the whole spec"):
        CoopBackendLLM(merged)


def test_missing_coop_names_coop_repo(monkeypatch):
    monkeypatch.setitem(sys.modules, "coop", None)
    with pytest.raises(ImportError, match="COOP_REPO"):
        CoopBackendLLM(load_conf("ego", call_log_dir=None))


def test_call_log_fields(endpoint, tmp_path):
    llm, _ = endpoint(lambda body: chat_reply(REACT + "\nAssigned!", prompt_tokens=321, completion_tokens=12))
    coop_backend.set_episode("5", run_id=0)
    llm.generate("UNIQUE-PROMPT-TEXT", "Assigned!")
    log_text = (tmp_path / "llm_calls" / "agent_0.jsonl").read_text()
    assert "UNIQUE-PROMPT-TEXT" not in log_text and "living_room_1" not in log_text
    row = log_rows(tmp_path, 0)[0]
    for key in ("episode_id", "call_index", "prompt_tokens", "completion_tokens", "cached_tokens",
                "reasoning_tokens", "latency_s", "finish_reason", "cost_usd", "retries", "error_kind"):
        assert key in row
    assert (row["episode_id"], row["call_index"], row["prompt_tokens"], row["completion_tokens"]) == ("5", 0, 321, 12)
    assert row["role"] == "ego" and row["stop_sent"] is llm.sends_stop


def test_stop_reaches_the_server_when_coop_supports_it(endpoint):
    llm, server = endpoint(lambda body: chat_reply(REACT))
    llm.generate("p", "Assigned!")
    llm.generate("q")
    first, second = (body for _p, _h, body in server.requests)
    if llm.sends_stop:  # coop.llm with the stop argument (plan section 5.3)
        assert first["stop"] == ["Assigned!"]
    else:
        assert "stop" not in first
    assert "stop" not in second


# ---------------------------------------------------------------------------
# invariant 2: no key in anything written


def test_key_never_written(endpoint, tmp_path):
    from habitat_llm.examples.run_accounting import build_run_info, write_or_check_run_info

    def reply(body):
        if body["messages"][-1]["content"] == "bad":
            return 401, {"error": f"invalid api key {SECRET}"}
        return chat_reply(REACT)

    llm, server = endpoint(reply, key=SECRET)
    llm.generate("good", "Assigned!")
    with pytest.raises(LLMCallFailed) as info:
        llm.generate("bad", "Assigned!")
    assert server.requests[0][1]["Authorization"] == f"Bearer {SECRET}"  # the key is used ...
    assert SECRET not in str(info.value)  # ... but never shown

    conf = load_conf("ego", call_log_dir=str(tmp_path / "llm_calls"))
    info_json = build_run_info(
        repo=str(tmp_path), coop_repo=None,
        agents={"agent_0": {"llm": OmegaConf.to_container(conf), "instruct": {"prompt": "x"}}},
        dataset_path="d", episode_ids=[], environ=dict(os.environ),
    )
    write_or_check_run_info(str(tmp_path / "run"), info_json, False, False, dict(os.environ))

    written = [os.path.join(root, f) for root, _d, files in os.walk(tmp_path) for f in files]
    assert any(p.endswith("agent_0.jsonl") for p in written)
    for path in written:
        with open(path, errors="replace") as f:
            assert SECRET not in f.read(), path
