"""Out-of-the-Box (`开箱即用`) Engine Optimization Deliverable Exporter (`deliverable.py`).

Generates a self-contained, directly deployable artifact directory `<run_dir>/deliverable/`:
- `engine.patch`: pure git diff of inference-engine internal source/kernel changes (`base_commit..current_commit`),
  excluding internal RedRSI-Serve JSON bookkeeping files.
- `apply_patch.sh`: idempotent verification + apply script (`git apply --check && git apply`).
- `start_server.sh`: exact reproducible launch command for the target topology (single-node or 1P1D).
- `VERIFICATION_REPORT.json` & `README.md`: baseline vs optimized throughput, speedup %, lossless accuracy
  evidence (`prob_diff`, `w_kl`, `error_rate`), and accepted commit ledger.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List


def _export_accepted_extensions(run_dir: pathlib.Path, out_dir: pathlib.Path, manifest: Dict[str, str]) -> None:
    """Copy only the exact libraries activated for the accepted manifest."""
    # This is the immutable active directory created by cold_runtime.activate_extensions.
    # The working directory and engine.csrc_build_dir may already be testing another build.
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    active = run_dir / "csrc_ext" / "active" / key
    destination = out_dir / "native_extensions"
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".extensions-") as staging:
        prepared = pathlib.Path(staging) / "next"
        prepared.mkdir()
        for name, build_id in manifest.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{2,48}", name) or not re.fullmatch(r"[0-9a-f]{64}", build_id):
                raise ValueError("Invalid accepted extension manifest")
            library = active / (name + ".so")
            if not library.is_file() or library.is_symlink() or active.is_symlink():
                raise FileNotFoundError(f"Missing accepted native extension {name}")
            shutil.copy2(library, prepared / library.name)
        # Replace the complete export to drop stale modules, including when
        # this accepted snapshot no longer needs any native extensions.
        if destination.exists() or destination.is_symlink():
            destination.rename(pathlib.Path(staging) / "previous")
        if manifest:
            prepared.rename(destination)


def export_out_of_the_box_deliverable(engine: Any, board: Any) -> Dict[str, Any]:
    """Export an out-of-the-box engine patch & deployment bundle under `<run_dir>/deliverable/`."""
    run_dir: pathlib.Path = pathlib.Path(board.run_dir)
    out_dir = run_dir / "deliverable"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine_dir: pathlib.Path = pathlib.Path(engine.engine_dir)
    base_commit = str(getattr(board, "base_commit", "") or "").strip()
    cur_commit = str(getattr(board, "current_commit", "") or "").strip()
    cold_only = getattr(engine, "cold_only", False) is True or getattr(board, "cold_only", False) is True
    launch_cfg = dict(getattr(engine, "launch_cfg", None) or getattr(board, "current_launch", None) or {})
    env = dict(getattr(engine, "env_overrides", None) or {})
    extensions = {}
    if cold_only:
        if cur_commit and cur_commit != base_commit:
            def accepted_snapshot(name: str) -> Dict[str, Any]:
                result = subprocess.run(
                    ["git", "show", f"{cur_commit}:{name}"], cwd=engine_dir,
                    capture_output=True, text=True, check=True,
                )
                return json.loads(result.stdout)

            launch_cfg = accepted_snapshot("orsi_accepted_launch.json")
            stages = accepted_snapshot("orsi_accepted_stage_overrides.json")
            extensions = stages.get("extensions") or {}
            env = stages.get("env") or {}
        else:
            # Only a baseline is available. Never infer accepted settings from
            # the mutable engine state while another candidate may be running.
            launch_cfg = dict(getattr(board, "current_launch", None) or {})
            env = {}
        # Controller-only observation hooks and sockets are absent in a standalone engine.
        if launch_cfg.get("worker_extension_cls") == "orsi_vllm_worker.RSIWorkerExtension":
            launch_cfg.pop("worker_extension_cls")
        profiler = launch_cfg.get("profiler_config")
        if isinstance(profiler, dict) and profiler.get("torch_profiler_dir") == str(run_dir / "vllm_profiles"):
            launch_cfg.pop("profiler_config")
        for key in ("weight_cache_mode", "weight_cache_socket", "weight_cache_timeout"):
            launch_cfg.pop(key, None)
        env = {k: v for k, v in env.items() if k != "PYTHONPATH" and not k.startswith(("OPEN_RSI_", "SGLANG_WEIGHT_CACHE_"))}
        _export_accepted_extensions(run_dir, out_dir, extensions)

    patch_text = ""
    changed_files: List[str] = []
    if base_commit and cur_commit and engine_dir.is_dir():
        diff_cmd = [
            "git",
            "diff",
            "--binary",
            base_commit,
            cur_commit,
            "--",
            ".",
            ":!orsi_accepted_launch.json",
            ":!orsi_accepted_stage_overrides.json",
        ]
        r_diff = subprocess.run(diff_cmd, cwd=engine_dir, capture_output=True, text=True, check=False)
        if r_diff.returncode == 0:
            patch_text = r_diff.stdout or ""
        r_names = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                base_commit,
                cur_commit,
                "--",
                ".",
                ":!orsi_accepted_launch.json",
                ":!orsi_accepted_stage_overrides.json",
            ],
            cwd=engine_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if r_names.returncode == 0:
            changed_files = [ln.strip() for ln in (r_names.stdout or "").splitlines() if ln.strip()]

    patch_fp = out_dir / "engine.patch"
    patch_fp.write_text(patch_text, encoding="utf-8")

    apply_sh = out_dir / "apply_patch.sh"
    apply_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'TARGET_ENGINE_DIR="${1:-.}"\n'
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'if [ ! -s "${SCRIPT_DIR}/engine.patch" ]; then\n'
        '  echo "[RedRSI-Serve] engine.patch is empty (launch-only configuration); nothing to patch."\n'
        "  exit 0\n"
        "fi\n"
        'git -C "${TARGET_ENGINE_DIR}" apply --check "${SCRIPT_DIR}/engine.patch"\n'
        'git -C "${TARGET_ENGINE_DIR}" apply "${SCRIPT_DIR}/engine.patch"\n'
        'echo "[RedRSI-Serve] Successfully applied lossless engine.patch to ${TARGET_ENGINE_DIR}"\n',
        encoding="utf-8",
    )
    apply_sh.chmod(0o755)

    # Reconstruct clean launch command without internal RedRSI-Serve hook vars
    py_bin = str(getattr(engine, "python_bin", "python3") or "python3")
    eng_kind = str(getattr(engine, "engine_kind", "sglang") or "sglang")
    entry_mod = "vllm.entrypoints.openai.api_server" if eng_kind == "vllm" else "sglang.launch_server"
    flags_fn = getattr(engine, "_launch_flags", None) or getattr(engine, "_dict_to_cli_flags", None)
    cli_flags = flags_fn(launch_cfg) if callable(flags_fn) else []
    env_exports = "\n".join(
        f"export {shlex.quote(str(k))}={shlex.quote(str(v))}"
        for k, v in sorted(env.items())
    )
    extension_path = (
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'export PYTHONPATH="${SCRIPT_DIR}/native_extensions${PYTHONPATH:+:${PYTHONPATH}}"\n'
        if extensions else ""
    )
    cmd_line = " ".join(shlex.quote(x) for x in [py_bin, "-m", entry_mod, *cli_flags])

    start_sh = out_dir / "start_server.sh"
    start_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# RedRSI-Serve Verified Out-of-the-Box Startup Script ({board.model_name} @ {board.topology_summary})\n"
        + (env_exports + "\n" if env_exports else "")
        + extension_path
        + f"exec {cmd_line}\n",
        encoding="utf-8",
    )
    start_sh.chmod(0o755)

    b_dict = board.full_dict()
    acc_items = [dataclasses.asdict(a) for a in getattr(board, "accepted_ledger", [])]
    report: Dict[str, Any] = {
        "generated_at": time.time(),
        "model_name": board.model_name,
        "engine_kind": eng_kind,
        "topology_summary": board.topology_summary,
        "engine_internal_only": bool(getattr(board, "engine_internal_only", False)),
        "base_commit": base_commit,
        "optimized_commit": cur_commit,
        "baseline_tok_s": board.baseline_tok_s,
        "optimized_tok_s": board.current_best_tok_s,
        "cumulative_speedup_pct": b_dict.get("cumulative_speedup_pct", 0.0),
        "baseline_full_ms": board.baseline_ms,
        "optimized_full_ms": board.current_best_ms,
        "changed_engine_files": changed_files,
        "patch_file": str(patch_fp),
        "accepted_optimizations": [
            {
                "seq_id": a.get("seq_id"),
                "agent_id": a.get("agent_id"),
                "role": a.get("role"),
                "apply_mode": a.get("apply_mode"),
                "target_scope": a.get("target_scope"),
                "hypothesis": a.get("hypothesis"),
                "after_tok_s": a.get("after_tok_s"),
                "speedup_pct": a.get("speedup_pct"),
                "gpu_eval_sec": a.get("gpu_eval_sec"),
                "git_commit": a.get("git_commit"),
                "accuracy_check": (a.get("eval_telemetry") or {}).get("accuracy_check"),
            }
            for a in acc_items
        ],
    }
    if cold_only:
        report["native_extensions"] = extensions
    (out_dir / "VERIFICATION_REPORT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    readme_lines = [
        f"# RedRSI-Serve Out-of-the-Box Engine Optimization Package (`{board.model_name}`)",
        "",
        f"- **Topology**: `{board.topology_summary}` (`{eng_kind}`)",
        f"- **Throughput**: `{board.baseline_tok_s:.2f} -> {board.current_best_tok_s:.2f} tok/s` (**`{b_dict.get('cumulative_speedup_pct', 0.0):+.2f}%`**)",
        f"- **Changed Engine Files ({len(changed_files)})**: `{changed_files}`",
        "",
        "## Quick Apply & Launch",
        "```bash",
        "bash apply_patch.sh /path/to/engine_repo",
        "PYTHONPATH=/path/to/engine_repo" + ("" if eng_kind == "vllm" else "/python") + " bash start_server.sh",
        "```",
    ]
    if extensions:
        readme_lines.extend([
            "",
            "Keep `native_extensions/` beside `start_server.sh`. The script adds the accepted libraries "
            "to PYTHONPATH. Use a deployment with a compatible Python, PyTorch and accelerator ABI.",
        ])
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return report
