#!/usr/bin/env python3
"""Check a served model before a PARTNR run: is thinking off, and does a ReAct action come back?

The counterpart of Collab-Overcooked's ``coop.check --pick``, whose probe expects the
Overcooked JSON reply and so cannot be reused for PARTNR's plain-text ReAct format. The
backend is built with ``coop.llm`` from the same environment variables as the
``coop_ego`` / ``coop_partner`` LLM configs. Each candidate of ``coop.check.CANDIDATES``
(``chat_template_kwargs``) is sent with one short ReAct prompt; it passes when the call has no
error, ``LLMResult.thinking`` is false, the reply was not cut by the token limit, and the reply
(cut at the stop word) contains an action line such as ``Navigate[kitchen_1]``. Candidates are
tried in coop's order and the first passing one is used.

  python -m habitat_llm.llm.check_backend --role ego --pick --report run/thinking_check_ego.jsonl

prints only the chosen JSON on stdout with ``--pick``. Exit code 1 if no candidate passes.
Imports nothing from habitat or torch beyond this package.
"""
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

# Environment variables per role, the same as habitat_llm/conf/llm/coop_<role>.yaml.
ROLE_ENV = {
    "ego": {
        "base_url_env": "ICRL_LLM_BASE_URL",
        "model_env": "ICRL_LLM_MODEL",
        "api_key_env": "ICRL_LLM_API_KEY",
        "chat_template_kwargs_env": "COOP_CHAT_TEMPLATE_KWARGS",
    },
    "partner": {
        "base_url_env": "ICRL_PARTNER_BASE_URL",
        "model_env": "ICRL_PARTNER_MODEL",
        "api_key_env": "ICRL_PARTNER_API_KEY",
        "chat_template_kwargs_env": "COOP_PARTNER_CHAT_TEMPLATE_KWARGS",
    },
}

STOPWORD = "Assigned!"
SYSTEM = (
    "You are an expert at task planning. Follow the action format specified in the prompt "
    "exactly. Continue the planning transcript with the next planning step only. Do not repeat "
    "previous steps or wrap your answer in Markdown code fences."
)
# A miniature of PARTNR's zero-shot ReAct prompt: same reply format and stop word.
TASK = """Task: Move the cup to the kitchen table.

House description:
kitchen_1: table_0
living_room_1: table_1

Objects: cup_0 is on table_1 in living_room_1.

Possible Actions:
- Navigate: Used for navigating to an entity. Example (Navigate[kitchen_1])
- Pick: Used for picking up an object. Example (Pick[cup_0])
- Place: Used for placing an object on a target location. Example (Place[cup_0, on, table_0, none, none])
- Wait: Used to make the agent stay idle for some time. Example (Wait[])
- Done: Used to indicate that the agent has finished the task. Example (Done[])

What is the next action to make progress towards completing the task?
Return your response in the following format

Thought: <reasoning for why you are taking the next action>
<next action call>
Assigned!
"""
ACTION_LINE = re.compile(r"^\s*[A-Z][A-Za-z]*\[[^\[\]\n]*\]\s*$", re.M)
THINKING_ON = {"enable_thinking": True}


def import_coop():
    """``coop.llm`` and ``coop.check.CANDIDATES``, with a message naming COOP_REPO."""
    try:
        from coop import llm
        from coop.check import CANDIDATES
    except ImportError as exc:
        repo = os.environ.get("COOP_REPO", "$HOME/work/collab-overcooked")
        raise ImportError(
            f"Cannot import coop.llm ({exc}). Put the Collab-Overcooked checkout's src on "
            f"PYTHONPATH (COOP_REPO={repo}; scripts/run_qwen38_partnr.sh does this)."
        ) from exc
    return llm, CANDIDATES


def backend_spec(role: str) -> Dict[str, Any]:
    env = ROLE_ENV[role]
    return {
        "type": "openai_compat",
        "base_url_env": env["base_url_env"],
        "model_env": env["model_env"],
        "api_key_env": env["api_key_env"],
        "json_mode": False,
        "params": {"temperature": 0.0, "top_p": 1.0},
        "max_retries": 1,
    }


def cut_at_stop(text: str, stop: str = STOPWORD) -> str:
    index = text.find(stop)
    return text if index < 0 else text[:index]


def has_action_line(text: str) -> bool:
    return bool(ACTION_LINE.search(cut_at_stop(text)))


def probe(backend, kwargs: Dict[str, Any], max_tokens: int = 256) -> Dict[str, Any]:
    backend.extra_body = {"chat_template_kwargs": kwargs}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    r = backend.chat(messages, max_tokens=max_tokens, seed=0, json_mode=False)
    action_ok = has_action_line(r.text)
    return {
        "chat_template_kwargs": kwargs,
        "error": r.error,
        "thinking": r.thinking,
        "reasoning_chars": len(r.reasoning),
        "completion_tokens": r.completion_tokens,
        "finish_reason": r.finish_reason,
        "action_ok": action_ok,
        "content": r.text[:200],
        "passes": not r.error and not r.thinking and r.finish_reason != "length" and action_ok,
    }


def run(role: str, candidates: List[Dict[str, Any]], llm_module) -> List[Dict[str, Any]]:
    """Probe results for every candidate, then the thinking-ON sanity probe."""
    backend = llm_module.build_backend(backend_spec(role), name=f"check_{role}")
    served = backend.models()
    if backend.model not in served:
        raise SystemExit(
            f"model {backend.model!r} not served at {backend.base_url}; available {served}"
        )
    results = [probe(backend, kwargs) for kwargs in candidates]
    on = probe(backend, THINKING_ON, max_tokens=512)
    on["note"] = "thinking requested ON (detector sanity check)"
    return results + [on]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=sorted(ROLE_ENV), default="ego")
    ap.add_argument("--pick", action="store_true", help="print only the first passing kwargs as JSON")
    ap.add_argument("--report", help="also write every probe result as JSON lines to this file")
    a = ap.parse_args(argv)

    llm_module, candidates = import_coop()
    rows = run(a.role, candidates, llm_module)
    lines = [json.dumps(dict(row, role=a.role)) for row in rows]
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, "w") as f:
            f.write("\n".join(lines) + "\n")
    if not a.pick:
        print("\n".join(lines))
    results, on = rows[:-1], rows[-1]
    passing = [r for r in results if r["passes"]]
    if not passing:
        print(
            f"No candidate turns thinking off with a ReAct action reply ({a.role}); "
            "see the probe results.",
            file=sys.stderr,
        )
        return 1
    if on["error"]:
        print(
            f"warning: the thinking-ON sanity request failed ({on['error'][:200]}), so the "
            "detector itself is unverified.",
            file=sys.stderr,
        )
    elif not on["thinking"]:
        print(
            "warning: thinking requested ON produced no reasoning text; the server may lack a "
            "reasoning parser, or the template ignores enable_thinking.",
            file=sys.stderr,
        )
    if a.pick:
        print(json.dumps(passing[0]["chat_template_kwargs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
