# CLAUDE.md

Notes for Claude Code (and other coding agents) working in this fork of
`facebookresearch/partnr-planner`.

## Read first

- [`docs/PARTNR_LABRUN_PLAN.md`](docs/PARTNR_LABRUN_PLAN.md): the plan for running PARTNR
  decentralized episodes (ego robot `agent_0`, LLM partner human `agent_1`) on the lab server
  with the same serving conventions, model, backend layer, failure accounting and provenance as
  the coop runs. Work proceeds in its order (W0 ... W6). W5 and W6 end with a report; stop there
  and wait for SJ's decision.
- The plan names `main` as the branch. Work on this fork currently happens on
  `feat/qwen38-table-partner` (SJ's decision, 2026-11-27). That branch also carries
  `table_partner/`, a repeated table-setting experiment with scripted partners and memory
  across days. It is outside the plan's scope (plan sections 1 and 14); do not build plan
  work on top of it and do not change it as part of plan steps.

## Invariants (plan section 2, short form)

1. Upstream baselines and `run_qwen35_partnr.sh` keep their behaviour. `local_chat.py` and
   `local_chat.yaml` stay unchanged. New behaviour only through new files and new config keys
   whose defaults reproduce the current code. Exception: `episode_indices` with `num_proc > 1`
   is an error.
2. API keys only from environment variables or `~/.coop_api_env` (mode 600). Never in configs,
   resolved Hydra configs, logs, traces or errors.
3. Tests make no network calls; use a local fake HTTP server.
4. Infrastructure failures are recorded per episode and per agent with their cause. Never drop
   episodes after seeing outcomes.
5. New runs use new output folders. A resume with different code is refused.
6. Record model ids, serving version, decoding settings, backend specs (without keys), and the
   hash and full text of every prompt template in the run folder.

## Lab server

- The user runs experiments on the lab cluster (`ssh iiscluster`). The repo is checked out at
  `~/work/partnr-research` (seen in the user's test output, 2026-11-29). The PARTNR environment
  is the repo's `.venv` (Python 3.9);
  the vLLM environment is `~/work/llm-serving/.venv-qwen35`. Do not suggest conda: the lab
  forbids conda installs and conda environments on the servers.
- GPUs are only visible inside Slurm jobs, started with `lab-run` (`lab-run --new ...` for a
  one-off job, or inside an interactive job from `lab-gpu start`). The login session has a
  limit of 8 CPU threads and 24 GiB RAM; tests, builds and runs do not go there.
- habitat-sim needs a GPU (EGL), so every job in this repo, including tests and heuristic or
  mock runs, uses at least `--gpus 1`. There are no `--gpus 0` jobs here. (To confirm once on
  the server that a `--gpus 0` job cannot create the habitat-sim context, then note it here.)
- LLM jobs go through `scripts/run_qwen38_partnr.sh` (below). When other GPU
  jobs run at the same time (the coop runs), use
  `lab-run --new --spare --gpus 1 --cpus 24 --mem 110G`. One GPU's guaranteed share is
  14 CPU threads, so 24 CPUs needs `--spare` (preemptible).
- `lab-run` passes the login session's environment variables into the job (lab guide,
  "Interactive Job"). Options are never abbreviated (`--gpus`, not `--gpu`). Write commands as
  the user does, with `--` between the `lab-run` options and the command, e.g.
  `lab-run --new --gpus 1 -- bash scripts/run_qwen38_partnr.sh ...` or
  `lab-run --new --gpus 1 -- env VAR=value .venv/bin/python -m ...`.
- `outputs/` is git-ignored and so not in the nightly code backup. Results worth keeping are
  copied to `~/ckpt/<run name>/`.

## Companion repository

The backend layer lives in Collab-Overcooked (`src/coop/llm.py`, branch
`claude/lucid-babbage-96q0zi`, default checkout `$HOME/work/collab-overcooked`). Changes to it
are made there, on its research branch, with its tests and its old-config equality check. Do
not vendor a modified copy into this repo.

## Tests

- Simulator-free tests run anywhere:
  `python -m pytest habitat_llm/tests/test_run_accounting.py habitat_llm/tests/test_check_backend.py habitat_llm/tests/test_coop_backend.py`
  and `python -m unittest table_partner.test_scenario`. The coop tests need the
  Collab-Overcooked checkout (`COOP_REPO`, default `~/work/collab-overcooked`) and are skipped
  without it; they talk only to a local fake server (`habitat_llm/tests/coop_test_utils.py`).
  The aggregation test of `test_run_accounting.py` is skipped outside the PARTNR environment.
- The rest of `habitat_llm/tests` needs the `hssd-partnr-ci` data and a GPU, so it runs on the
  lab server under `lab-run --new --gpus 1`.

## Serving script (plan W1)

`scripts/run_qwen38_partnr.sh <baseline config> hydra.run.dir=<dir> [overrides]` is the port of
coop's `run_qwen38_days.sh`: same variables and defaults except `GPU_MEM` (0.75, or 0.85 with
`SPLIT_GPU=1`) and `MAX_NUM_SEQS` (8, at least `num_proc`). It writes `vllm.log`, the thinking
check (`habitat_llm/llm/check_backend.py`, coop's `CANDIDATES` with a ReAct probe) and
`planner.log` to `<run dir>/serve_<time>_<job>_<pid>/`.

## Backend adapter (plan W2)

`habitat_llm/llm/coop_backend.py` (`CoopBackendLLM`) with `conf/llm/coop_ego.yaml` (agent 0,
`ICRL_LLM_*`) and `conf/llm/coop_partner.yaml` (agent 1, `ICRL_PARTNER_*`): the transcript goes
through `coop.llm.build_backend`, the reply is cut at the stop word, failures raise
`LLMCallFailed(kind)`, and every call is a line in `<run dir>/llm_calls/agent_<uid>.jsonl`.
`planner_demo` reports the episode with `set_episode` for the per-call seeds. The stop word is
sent to the server only when `coop.llm`'s `Backend.chat` has a `stop` argument
(Collab-Overcooked commit "Add an optional stop argument to Backend.chat"); otherwise the
adapter's cut is the only mechanism and `chars_after_stop` in the call log shows the waste.
Python 3.9 (the PARTNR environment) imports `coop.llm`; its read timeouts raise
`socket.timeout`, which older `coop.llm` let through, so the adapter also maps `OSError` to
`LLMCallFailed`.

An API backend replaces the whole `backend` spec with two overrides,
`'~evaluation.agents.agent_0.planner.plan_config.llm.backend'` and
`'+evaluation.agents.agent_0.planner.plan_config.llm.backend={ref: astra, json_mode: false}'`.
The plan's single override (`...llm.backend='{ref: astra, json_mode: false}'`) does not work: Hydra
refuses the unknown key `ref`, and with `++` it merges into the local-server spec, which would
put `type: openai_compat` on top of the registry entry; the adapter refuses that merged spec.

## Baseline config (plan W3)

`baselines/decentralized_coop`: the defaults of `decentralized_zero_shot_react_summary` with
`coop_ego` / `coop_partner` as the two LLMs, `constrained_generation: False` and no
`inference_mode`, `count_failures` and `write_run_info` on, `val_mini` by default.
`habitat_llm/tests/test_decentralized_coop_config.py` checks the composition (PARTNR environment).

## Run accounting keys (plan W4)

`planner_demo` reads two optional keys, both off by default (old behaviour):

- `evaluation.count_failures`: episodes that raise stay in the results with a `status`
  (`habitat_llm/examples/run_accounting.py`), count as 0 in `task_percent_complete` and
  `task_state_success`, and the run and end logs get `n_episodes`, `n_failed` and `n_<status>`.
  The episode CSV then has a fixed column layout.
- `evaluation.write_run_info`: writes `run_info.json` into `hydra.run.dir` once; a new run in a
  used folder, or a resume with different code, is refused.

On a baseline config that does not define them, set them with `++evaluation.count_failures=True`
(Hydra struct configs reject plain overrides of unknown keys).

## Replies to the user

End every update with the commands to pull the branch and the `lab-run` commands to run, each
in its own `bash` block.
