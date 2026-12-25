# RedRSI-Serve — AI Agent One-Click Reproduction Protocol (`AGENTS.md`)

This file is the machine-readable operating interface for coding agents (**Claude Code**, **Codex**, **Cursor**, **Antigravity**, **DeepSeek Harness**, etc.) to reproduce **RedRSI-Serve** deterministically in one session.

> **Hard Guardrails**
> - Do **not** modify `tests/`, `engines/verify_lossless.py`, or any golden reference files.
> - Do **not** print or commit raw API keys (`.redrsi.env` is gitignored).
> - Report **only** verified numbers read directly from the selected run's `shared_board.json` or the ablation JSON output. Never invent metrics.

---

## Deterministic 4-Step State Machine

### Step 0 — 0-GPU Control-Plane Verification (Always Run First, ~15s)

Run the built-in standard-library test suite (zero external `pip` dependencies):

```bash
PYTHONPATH=. python3 -m unittest discover -s tests
./redrsi-serve demo --once
```

- **Pass criteria**: Both commands exit `0` (`unittest` prints `OK`, `demo --once` renders the TUI frame and writes `runs/latest/shared_board.json`).
- If Step 0 fails, stop and report the exact traceback.

---

### Step 1 — Machine-Readable Environment Probe (`doctor --json`)

Run the preflight doctor to discover GPU/NPU hardware, installed serving engine (`sglang` / `vllm` / `vllm-ascend`), LLM API configuration, disk headroom, and active locks:

```bash
./redrsi-serve doctor --json \
  ${MODEL_PATH:+--model "$MODEL_PATH"} \
  --check-api
```

Inspect the returned JSON fields:
- `accelerator.has_accelerator`: `true` if NVIDIA GPU, Huawei Ascend NPU, or AMD ROCm is detected.
- `engines.recommended_engine_kind`: `"sglang"` or `"vllm"` (used for both CUDA vLLM and Ascend vLLM-Ascend).
- `llm_api.configured` & `llm_api.reachable`: Whether `.redrsi.env` (or shell env) has a valid OpenAI-compatible solver endpoint.
- `accelerator_lock.held`: If `true`, another controller owns the pod's accelerators — run `./redrsi-serve stop` first.
- `missing_for_live_rsi`: Exact list of missing prerequisites.

**Branching Rules:**
1. **No GPU/NPU (`accelerator.has_accelerator == false`)**:
   - Step 0 already completed the 0-GPU showcase (`runs/latest/shared_board.json`). Stop here and emit the Step 3 verdict with `"mode": "0-gpu-demo"`.
2. **User requested Scenario 3-Way Ablation (`Track B`)**:
   - Requires `ready_for.ablation_3way == true` and a valid `MODEL_PATH` (does **not** require `OPENAI_API_KEY`). Proceed to **Step 2B**.
3. **Live Autonomous RSI Optimization (`Track A`, default on GPU/NPU pods)**:
   - Requires `ready_for.live_rsi == true`.
   - If `missing_for_live_rsi` is non-empty (for example `OPENAI_API_KEY` or `model_path(--model)`), **stop and ask the user ONLY for the missing fields** (do not guess credentials or fabricate a fake model directory).
   - Once provided, write `.redrsi.env` (only if missing) and re-run `./redrsi-serve doctor --json --model "$MODEL_PATH" --check-api` to confirm `ready_for.live_rsi == true`, then proceed to **Step 2A**.

---

### Step 2A — Track A: Run Live Autonomous RSI Optimization

On `wangcai-coldstart`, every evaluated candidate starts fresh workers with in-place code and scheduler updates disabled. Keep parallel agents and dynamic workflow evolution enabled by default. Supported NVIDIA SGLang deployments prefer compatible IPC weights and fall back to a full load if IPC is unavailable or fails to start. See the [cold-start guide](docs/cold-start/feasibility.md).

`cold_only` is built in. Omit the unsupported `--evaluation-mode` option and the compatibility-only `--allow-cold-restart` flag.

Start from the unmodified minimal baseline (`--minimal-baseline`, `1.00x`) using the pod's installed engine snapshot (`--engine-src auto`, leaves global `site-packages` untouched):

```bash
./redrsi-serve start \
  --model "$MODEL_PATH" \
  --engine-src auto \
  --engine-kind "${ENGINE_KIND:-auto}" \
  --minimal-baseline \
  --agent-mode parallel \
  --max-minutes "${MAX_MINUTES:-30}" \
  --daemon
```

**Headless Monitoring Loop (No TTY Required):**
After a successful start, set `RUN_DIR` to the absolute path printed as `Run directory`. Keep this path for all Track A commands and the final verdict, even if `runs/latest` changes. If the path is missing or the board has `is_demo=true`, report the problem without falling back to `runs/latest`.

Poll `$RUN_DIR/shared_board.json` every 30–60 seconds until `status` starts with `stopped_` or the requested budget is reached. Check `stop_reason` for the outcome.

Verify `evaluation_mode=cold_only` and `apply_mode=structural_reload` on measured trials. When `latest_weight_cache.ready` is true, check `generation` and `mode` (`hit` = reused, `rebuilt` = newly loaded cache, `full` = standalone load). Report `execution_failure_count` separately from rejected trials.

```bash
./redrsi-serve tui --once --run-dir "${RUN_DIR:?}"
python3 -c 'import json, sys; b=json.load(open(sys.argv[1])); print(b.get("status"), "base=", b.get("baseline_tok_s"), "best=", b.get("current_best_tok_s"), "accepted=", len(b.get("accepted_ledger", [])), "rejected=", b.get("rejected_count", 0))' "${RUN_DIR:?}/shared_board.json"
```

**Optional Outer-Loop Distillation & Graceful Shutdown:**
```bash
./redrsi-serve evolve --run-dir "${RUN_DIR:?}"
./redrsi-serve stop --run-dir "${RUN_DIR:?}"
```

---

### Step 2B — Track B: Reproduce Published Scenario 3-Way Controlled Ablation

List all 8 pre-packaged scenario releases under `engines/releases/`:

```bash
python3 engines/run_3way_ablation.py --list
```

Run the controlled 3-way ablation (`minimal` vs. `vanilla-engine` vs. `full` patched engine) with deterministic `temperature=0.0` golden parity verification:

```bash
python3 engines/run_3way_ablation.py \
  --scenario "${SCENARIO:-sglang-8xH800-Qwen-27B}" \
  --model-path "$MODEL_PATH" \
  --output-json runs/ablation_result.json
```

---

### Step 3 — Return Machine-Readable Verdict

Read `$RUN_DIR/shared_board.json` for Track A, `runs/latest/shared_board.json` for the 0-GPU Demo, or `runs/ablation_result.json` for Track B. Return a concise JSON summary with the actual artifact path in `run_dir_or_report`.

```json
{
  "mode": "live_rsi | 3way_ablation | 0-gpu-demo",
  "status": "converged | stopped | stopped_error | demo_ok",
  "hardware": "<from doctor.accelerator.count + name>",
  "engine": "<sglang | vllm | vllm-ascend>",
  "unit_tests_passed": true,
  "baseline_tok_s": 0.0,
  "best_tok_s": 0.0,
  "speedup_x": 1.0,
  "accepted_trials": 0,
  "rejected_trials": 0,
  "gpu_busy_ratio_pct": 0.0,
  "lossless_verified": true,
  "run_dir_or_report": "<actual artifact path>"
}
```

**Field Mapping Reference:**
- **Track A (`$RUN_DIR/shared_board.json`)**:
  - `baseline_tok_s` ← `baseline_tok_s`
  - `best_tok_s` ← `current_best_tok_s`
  - `speedup_x` ← `round(current_best_tok_s / baseline_tok_s, 2)` (or `1 + cumulative_speedup_pct / 100`)
  - `accepted_trials` ← `len(accepted_ledger)`
  - `rejected_trials` ← `rejected_count`
  - `gpu_busy_ratio_pct` ← `gpu_lock.gpu_busy_ratio_pct`
- **Track B (`runs/ablation_result.json`)**:
  - `baseline_tok_s` ← `summary.minimal_tok_s`
  - `best_tok_s` ← `summary.full_openrsi_tok_s`
  - `speedup_x` ← `summary.speedup_a_vs_minimal_deploy` (also report `summary.speedup_b_vs_vanilla_engine`)
  - `lossless_verified` ← `summary.lossless_passed`

---

## Fast Troubleshooting Table

| Symptom | Diagnostic Command | Action |
| :--- | :--- | :--- |
| `Another RedRSI-Serve controller owns this pod's accelerators` | `./redrsi-serve doctor --json` | Run `./redrsi-serve stop`, wait 3s, re-run `doctor` |
| `status == "stopped_error"` during bootstrap | `tail -n 60 "${RUN_DIR:?}/daemon.log"` and `tail -n 60 "${RUN_DIR:?}"/engine-*.log` | Check OOM / missing `--engine-kind vllm` on vLLM or Ascend pods |
| LLM API timeout or `401 Unauthorized` | `./redrsi-serve doctor --check-api` | Verify `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` in `.redrsi.env` |
| Air-gapped / offline pod cannot reach GitHub | `./redrsi-serve start --engine-src auto ...` | Keep `--engine-src auto`; it snapshots the installed package locally with zero internet access |
