#!/usr/bin/env python3
"""PARTNR LLM adapter over Collab-Overcooked's backend layer (``coop.llm``), plan W2.

``CoopBackendLLM`` sends the planner transcript through ``coop.llm.build_backend``, so the
PARTNR runs share the coop runs' retries, concurrency limit, cost ledger, budget stop and
backend registry (``{ref: astra}``, ``{ref: opus}``). It needs ``$COOP_REPO/src`` on
``PYTHONPATH`` (``scripts/run_qwen38_partnr.sh`` sets it).

- Messages: the config's system message, then the transcript as one user message (as
  ``local_chat``). Grammar-constrained generation is rejected.
- The reply is cut at the first stop word; the planner appends the stop word itself. Once
  ``coop.llm`` backends accept ``stop`` it is also sent to the server.
- Per-call seed from (episode id, agent uid, call index). ``planner_demo`` reports the current
  episode with ``set_episode``.
- An HTTP or transport error, a timeout, an empty reply, a reply cut by the token limit before
  the stop word, or the cost budget raises ``LLMCallFailed(kind)`` (``http | timeout | length | empty | budget``),
  which ``planner_demo``'s failure accounting records per episode and agent.
- One JSON line per call in ``<call_log_dir>/agent_<uid>.jsonl``: tokens, latency, finish
  reason, cost, retries, error kind. No prompt or reply text and no keys.
"""

import hashlib
import inspect
import json
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional

from omegaconf import DictConfig, OmegaConf

from habitat_llm.llm.base_llm import BaseLLM

FAILURE_KINDS = ("http", "timeout", "length", "empty", "budget")

_episode_lock = threading.Lock()
_episode: Dict[str, Any] = {"episode_id": None, "run_id": None}


def set_episode(episode_id: Any, run_id: Any = None) -> None:
    """Called by ``planner_demo`` before each episode (per process)."""
    with _episode_lock:
        _episode["episode_id"] = None if episode_id is None else str(episode_id)
        _episode["run_id"] = run_id


def current_episode() -> Dict[str, Any]:
    with _episode_lock:
        return dict(_episode)


def call_seed(episode_id: Optional[str], agent_uid: Optional[int], call_index: int) -> int:
    key = f"{episode_id}|{agent_uid}|{call_index}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2**31)


def cut_at_stop(text: str, stop: Any) -> str:
    stops = [stop] if isinstance(stop, str) else list(stop or [])
    cut = len(text)
    for word in stops:
        if word:
            index = text.find(word)
            if 0 <= index < cut:
                cut = index
    return text[:cut]


class LLMCallFailed(RuntimeError):
    """An LLM call that the planner cannot use; ``kind`` is one of ``FAILURE_KINDS``."""

    def __init__(self, kind: str, role: str, agent_uid: Optional[int], detail: str = ""):
        if kind not in FAILURE_KINDS:
            raise ValueError(f"unknown LLM failure kind {kind!r}")
        self.kind, self.role, self.agent_uid = kind, role, agent_uid
        super().__init__(f"LLM call failed ({kind}) for the {role} (agent {agent_uid}): {detail}")


def _error_kind(error: str) -> str:
    lowered = error.lower()
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    return "http"


def _plain(node: Any) -> Any:
    if isinstance(node, DictConfig):
        return OmegaConf.to_container(node, resolve=True)
    return node


class CoopBackendLLM(BaseLLM):
    def __init__(self, conf: DictConfig):
        if "generation_params" not in conf:
            conf = OmegaConf.merge(conf, {"generation_params": {}})
        super().__init__(conf)
        try:
            from coop import llm as coop_llm
        except ImportError as exc:
            repo = os.environ.get("COOP_REPO", "$HOME/work/collab-overcooked")
            raise ImportError(
                f"Cannot import coop.llm ({exc}). Put the Collab-Overcooked checkout's src on "
                f"PYTHONPATH (COOP_REPO={repo}; scripts/run_qwen38_partnr.sh does this)."
            ) from exc
        self._coop = coop_llm
        self.role = str(conf.get("role", "ego"))
        uid = conf.get("agent_uid", None)
        self.agent_uid = None if uid is None else int(uid)
        self.spec = _plain(conf.backend)
        if isinstance(self.spec, dict) and "ref" in self.spec and self.spec.get("type") == "openai_compat":
            # A Hydra override merges into the local-server spec instead of replacing it, and
            # coop.llm would then apply openai_compat on top of the registry entry.
            raise ValueError(
                f"backend for the {self.role} has ref={self.spec['ref']!r} merged into the local "
                "server spec. Replace the whole spec: '~<path>.llm.backend' '+<path>.llm.backend="
                "{ref: NAME, json_mode: false}'."
            )
        self.backend = coop_llm.build_backend(self.spec, name=self.role)
        self.system_message = str(conf.get("system_message", "") or "")
        self.max_tokens = int(conf.get("max_tokens", 1024))
        self.sends_stop = "stop" in inspect.signature(self.backend.chat).parameters
        try:
            log_dir = conf.get("call_log_dir", None)
        except Exception:  # an unresolvable ${hydra:...} outside a Hydra run
            log_dir = None
        self.call_log = (
            os.path.join(str(log_dir), f"agent_{self.agent_uid if self.agent_uid is not None else self.role}.jsonl")
            if log_dir
            else None
        )
        self._calls: Dict[Any, int] = {}
        self._secrets = self._secret_values()
        self.response: Any = None

    def _secret_values(self) -> List[str]:
        names = {self.spec.get("api_key_env")} if isinstance(self.spec, dict) else set()
        names |= {"ICRL_LLM_API_KEY", "ICRL_PARTNER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
        return [v for v in (os.environ.get(n or "", "") for n in names) if len(v) >= 8]

    def _scrub(self, text: str) -> str:
        for value in self._secrets:
            text = text.replace(value, "[redacted]")
        return text

    def _next_index(self, episode_id: Optional[str]) -> int:
        index = self._calls.get(episode_id, 0)
        self._calls[episode_id] = index + 1
        return index

    def _log(self, row: Dict[str, Any]) -> None:
        if not self.call_log:
            return
        os.makedirs(os.path.dirname(self.call_log), exist_ok=True)
        with open(self.call_log, "a") as f:
            f.write(self._scrub(json.dumps(row, sort_keys=True)) + "\n")

    def generate(self, prompt, stop=None, max_length=None, generation_args=None):
        if generation_args:
            raise ValueError(
                "Grammar-constrained generation is not supported by CoopBackendLLM. "
                "Set constrained_generation=False."
            )
        if not isinstance(prompt, str):
            raise TypeError("CoopBackendLLM accepts text prompts only.")

        episode = current_episode()
        index = self._next_index(episode["episode_id"])
        seed = call_seed(episode["episode_id"], self.agent_uid, index)
        messages = []
        if self.system_message:
            messages.append({"role": "system", "content": self.system_message})
        messages.append({"role": "user", "content": prompt})
        max_tokens = int(max_length if max_length is not None else self.max_tokens)
        kwargs: Dict[str, Any] = {"max_tokens": max_tokens, "seed": seed}
        if stop and self.sends_stop:
            kwargs["stop"] = [stop] if isinstance(stop, str) else list(stop)

        row: Dict[str, Any] = {
            "time": time.time(),
            "pid": os.getpid(),
            "role": self.role,
            "agent_uid": self.agent_uid,
            "episode_id": episode["episode_id"],
            "run_id": episode["run_id"],
            "call_index": index,
            "seed": seed,
            "max_tokens": max_tokens,
            "stop_sent": "stop" in kwargs,
        }
        t0 = time.time()
        try:
            result = self.backend.chat(messages, **kwargs)
        except self._coop.BudgetExceeded as exc:
            row.update(error_kind="budget", error=self._scrub(str(exc)), latency_s=time.time() - t0)
            self._log(row)
            raise LLMCallFailed("budget", self.role, self.agent_uid, self._scrub(str(exc))) from None
        except OSError as exc:
            # Transport errors that coop.llm lets through, e.g. socket.timeout on Python 3.9
            # (not a TimeoutError there) with a coop.llm older than its 3.9 timeout fix.
            kind = "timeout" if isinstance(exc, (TimeoutError, socket.timeout)) else "http"
            detail = self._scrub(f"{type(exc).__name__}: {exc}")
            row.update(error_kind=kind, error=detail[:500], latency_s=round(time.time() - t0, 3))
            self._log(row)
            raise LLMCallFailed(kind, self.role, self.agent_uid, detail[:500]) from None

        self.response = result
        text = result.text or ""
        reply = cut_at_stop(text, stop)
        row.update(
            latency_s=round(result.latency_s or (time.time() - t0), 3),
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cached_tokens=result.cached_tokens,
            cache_write_tokens=result.cache_write_tokens,
            reasoning_tokens=result.reasoning_tokens,
            cost_usd=round(result.cost_usd, 6),
            retries=result.retries,
            rate_limited_s=round(result.rate_limited_s, 2),
            served_model=result.served_model,
            thinking=result.thinking,
            reply_chars=len(reply),
            chars_after_stop=len(text) - len(reply),
        )
        kind, detail = None, ""
        stopped = len(reply) < len(text)  # the stop word came back: the reply before it is complete
        row["stop_found"] = stopped
        if result.error:
            kind, detail = _error_kind(result.error), self._scrub(result.error)
        elif result.finish_reason == "length" and not stopped:
            kind, detail = "length", f"reply reached max_tokens={max_tokens}"
        elif not reply.strip():
            kind, detail = "empty", f"finish_reason={result.finish_reason!r}"
        row["error_kind"] = kind
        if detail:
            row["error"] = detail[:500]
        self._log(row)
        if kind:
            raise LLMCallFailed(kind, self.role, self.agent_uid, detail[:500])
        return reply
