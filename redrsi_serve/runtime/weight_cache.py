"""Safety checks for a controller-owned, standalone SGLang weight cache."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import pickle
import re
import shutil
import socket
import stat
import struct
import subprocess
import tempfile
import time

from redrsi_serve.engine_taxonomy import _IPC_PROOF_MARKER
from redrsi_serve.process_ownership import owned_processes, reap_zombie_children, terminate_owned


class IPCStartupError(RuntimeError):
    """Retry this exact candidate once with the daemon stopped."""


# Unknown flags participate in the signature. Only settings known to be
# independent of parameter/buffer construction can change across clients.
_WORKER_ONLY = {
    "max_running_requests", "max_queued_requests", "chunked_prefill_size",
    "max_prefill_tokens", "schedule_policy", "schedule_conservativeness",
    "schedule_low_priority_values_first", "schedule_small_batch_threshold",
    "disable_overlap_schedule", "num_continuous_decode_steps", "stream_interval",
    "cuda_graph_bs", "cuda_graph_bs_decode", "cuda_graph_max_bs", "cuda_graph_max_bs_decode",
    "cuda_graph_backend_prefill", "disable_cuda_graph", "disable_decode_cuda_graph",
    "disable_prefill_cuda_graph", "mem_fraction_static", "skip_server_warmup",
    "enable_metrics", "log_level",
}


def signature(engine, launch, env):
    """Fingerprint resolved model files and loader inputs without reading shards."""
    model = pathlib.Path(launch.get("model_path") or engine.model_path).resolve()
    manifest = []
    for path in sorted(model.rglob("*")):
        if path.suffix in {".pyc", ".lock"} or not path.is_file():
            continue
        info = path.stat()
        manifest.append((str(path.relative_to(model)), info.st_dev, info.st_ino,
                         info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    cfg = {k: v for k, v in launch.items() if k not in _WORKER_ONLY and not k.startswith("_")}
    inputs = {k: v for k, v in env.items() if k.startswith(("CUDA_", "NVIDIA_", "SGLANG_", "TORCH_", "PYTORCH_", "LD_"))
              or k in ("PYTHONPATH", "PATH") or k in getattr(engine, "env_overrides", {})}
    payload = [str(model), manifest, cfg, inputs, str(engine.python_bin), str(engine.engine_dir)]
    return (hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest(),)


def _pure_forward_changes(before, after):
    """Accept only changes confined to side-effect-free forward computations."""
    def split(text):
        tree = ast.parse(text)
        bodies = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and re.fullmatch(r"_?forward(_\w+)?", node.name):
                bodies.append(ast.Module(body=node.body, type_ignores=[]))
                node.body = []
        return ast.dump(tree), bodies

    old_tree, old = split(before)
    new_tree, new = split(after)
    if old_tree != new_tree or len(old) != len(new):
        return False
    for a, b in zip(old, new):
        if ast.dump(a) == ast.dump(b):
            continue
        for node in ast.walk(b):
            if isinstance(node, (ast.Global, ast.Nonlocal, ast.AugAssign, ast.Delete, ast.Import,
                                 ast.ImportFrom, ast.With, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                return False
            if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
                return False
            if isinstance(node, ast.Call):
                if any(k.arg in (None, "out", "inplace") for k in node.keywords) or any(
                        isinstance(arg, ast.Starred) for arg in node.args):
                    return False
                # Deliberately small set. A call into an unknown kernel can
                # write through an alias even without a Python assignment.
                func = ast.unparse(node.func)
                if func in {"F.relu", "F.silu", "torch.nn.functional.silu"} and len(node.args) > 1:
                    return False  # positional inplace=True
                if func not in {
                    "torch.mm", "torch.matmul", "torch.bmm", "torch.add", "torch.mul",
                    "torch.cat", "torch.stack", "torch.sigmoid", "torch.tanh", "torch.relu",
                    "torch.nn.functional.silu", "F.silu", "F.linear", "F.gelu", "F.relu",
                }:
                    return False
    return True


def _safe_sources(engine):
    """Compare accepted changes *and* unstaged edits with the initial snapshot."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=engine.engine_dir, text=True,
                                       stderr=subprocess.DEVNULL, timeout=15)

    anchor = engine.run_dir / "weight_cache_base.txt"
    if not anchor.exists():
        if (engine.engine_dir / "orsi_accepted_launch.json").exists():
            return False  # Resuming an older run without a known clean base.
        anchor.write_text(git("rev-parse", "HEAD").strip())
    base = anchor.read_text().strip()
    if not re.fullmatch("[0-9a-f]{40,64}", base):
        return False
    changed = set(git("diff", "--name-only", "--no-renames", "-z", base, "--").split("\0"))
    changed.update(git("ls-files", "--others", "--exclude-standard", "-z").split("\0"))
    for name in changed - {"", "orsi_accepted_launch.json", "orsi_accepted_stage_overrides.json"}:
        if name.endswith((".pyc", ".pyo")):
            continue
        if (not re.fullmatch(r"(python/)?sglang/srt/(layers|models)/.+\.py", name)
                or re.search(r"weight|loader|quantization|sharding", name)):
            return False
        path = engine.engine_dir / name
        if path.is_symlink() or not _pure_forward_changes(git("show", base + ":" + name), path.read_text()):
            return False
    return True


def bypass_reason(engine, launch):
    """Uncertain safety disables only the optimization, never the proposal."""
    if getattr(engine, "peer_hosts", None) or int(launch.get("nnodes") or 1) != 1:
        return "multi-node"
    if getattr(engine, "_ipc_has_native_extension", False):
        return "native extension"
    # DFlashWorkerV2 may copy the draft's trained mask embedding directly
    # into the target model. A rejected candidate must not mutate the daemon.
    if str(launch.get("speculative_algorithm") or "").strip().upper() == "DFLASH":
        return "DFLASH may modify target embeddings"
    if any(launch.get(key) for key in ("enable_eplb", "enable_lora", "lora_paths",
                                       "enable_memory_saver", "cpu_offload_gb", "enable_weights_cpu_backup",
                                       "enable_draft_weights_cpu_backup", "ple_offload_embedding",
                                       "quantize_and_serve", "rl_quant_profile", "weight_cache_socket",
                                       "force", "tp_rank", "pp_rank", "gpu_id", "dist_init_method")):
        return "mutable weights or unsupported topology"
    if any(k.startswith(("modelopt_", "remote_instance_weight_loader_")) and v for k, v in launch.items()):
        return "custom weight loader"
    if launch.get("load_format") not in (None, "auto", "safetensors", "pt"):
        return "custom weight loader"
    if any(launch.get(k) for k in ("json_model_override_args", "quantization_param_path",
                                   "model_impl", "model_loader_extra_config", "hf_config_path")):
        return "custom model configuration"
    if any(k in engine.env_overrides for k in ("PYTHONPATH", "LD_PRELOAD", "PATH", "LD_LIBRARY_PATH")):
        return "custom runtime libraries"
    root = engine.engine_dir
    if (root / "python/sglang").is_dir():
        root = root / "python"
    srt = root / "sglang/srt"
    if _IPC_PROOF_MARKER not in (srt / "weight_cache/ipc_loader.py").read_text():
        return "unsupported IPC loader"
    if launch.get("speculative_algorithm") and (
        "self.is_draft_model =" not in (srt / "configs/model_config.py").read_text()
        or "WeightCache Client + Speculative Draft Fallback" not in (srt / "arg_groups/model_path_hook.py").read_text()
    ):
        return "draft identity unavailable"
    if pathlib.Path(launch.get("model_path") or engine.model_path).resolve() != engine.model_path.resolve():
        return "model path override"
    if not _safe_sources(engine):
        return "unverified weight access in source"
    return ""


def _ping(path, pid):
    """Check kernel peer identity and a fixed response. Never unpickle peer data."""
    def frame(obj):
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        return struct.pack("!I", len(data)) + data

    node = path.lstat()
    if not stat.S_ISSOCK(node.st_mode) or node.st_uid != os.getuid():
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(1.0)
        client.connect(str(path))
        peer, uid, _ = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if peer != pid or uid != os.getuid():
            return False
        client.sendall(frame({"type": "ping"}))
        expected = frame({"status": "ok"})
        with client.makefile("rb") as stream:
            return stream.read(len(expected)) == expected


def rank_manifest(engine, tp, pp):
    """Validate all TP/PP ranks of every independent DP launcher."""
    groups = engine._weight_cache_procs
    if not groups or any(p.poll() is not None for p in groups):
        return {}
    required = {(p.pid, t, i) for p in groups for t in range(tp) for i in range(pp)}
    paths = list(engine._weight_cache_dir.glob("w_*.ready"))
    if len(paths) != len(required):
        return {}
    ranks = {}
    try:
        for path in paths:
            fields = dict(line.split("=", 1) for line in path.read_text().splitlines())
            pid = int(fields["pid"])
            config = ast.literal_eval(fields["config"])
            sock = path.with_suffix(".sock")
            t, i = config["tp_rank"], config["pp_rank"]
            key = (os.getpgid(pid), t, i)
            if (key not in required or config["tp_size"] != tp or config["pp_size"] != pp
                    or pid in ranks or not _ping(sock, pid)):
                return {}
            required.remove(key)
            ranks[pid] = (str(sock), t, i)
    except (OSError, ValueError, TypeError, SyntaxError, KeyError):
        return {}
    return ranks if not required else {}


def verify_mapping(engine):
    """Called only after the new worker generation passed its health check."""
    expected = engine._weight_cache_ranks
    if not expected or expected != rank_manifest(engine, *engine._weight_cache_shape):
        raise IPCStartupError("daemon rank health changed")
    owned = dict(owned_processes(engine.run_dir))
    seen = set()
    clients = set()
    try:
        for path in engine._weight_cache_proof.glob("*.json"):
            record = json.loads(path.read_text())
            pid = record["daemon"]
            worker = record["worker"]
            if (record["generation"] != engine._generation_id or worker not in owned
                    or worker in clients or path.stem != str(worker)
                    or pid in seen or expected[pid] != (record["socket"], record["tp_rank"], record["pp_rank"])):
                raise IPCStartupError("invalid client mapping")
            state = pathlib.Path(f"/proc/{worker}/stat").read_text().rsplit(")", 1)[1].split()
            if state[0] == "Z" or state[19] != owned[worker]:
                raise IPCStartupError("IPC client no longer alive")
            seen.add(pid)
            clients.add(worker)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise IPCStartupError("unreadable mapping proof") from exc
    if seen != set(expected):
        raise IPCStartupError("incomplete client mapping")
    engine.last_weight_cache_event.update(daemon_pids=sorted(seen), worker_pids=sorted(clients))


def wait_for_exit(identities, timeout=4.0):
    """Do not release backing memory or launch replacements over live ranks."""
    deadline = time.monotonic() + timeout
    pending = set(identities)
    while pending:
        for pid, birth in list(pending):
            try:
                fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                if fields[0] != "Z" and fields[19] == birth:
                    continue
            except (FileNotFoundError, ProcessLookupError):
                pass
            pending.remove((pid, birth))
        if pending:
            if time.monotonic() >= deadline:
                raise RuntimeError("Previous engine processes did not exit")
            time.sleep(0.1)
    reap_zombie_children(identities)


def ipc_failure(log):
    """A success/info log naming IpcModelLoader is not evidence of failure."""
    return bool(re.search(
        r"(?:Error|Exception):[^\n]*(?:IpcModelLoader|WeightCache|weight.cache|CUDA IPC|ipc_loader)"
        r"|\[IpcModelLoader\][^\n]*(?:refused|failed|not found|mismatch|died)"
        r"|unrecognized arguments: --weight-cache-mode", log, re.I))


def stop_daemons(engine):
    """Terminate only process groups spawned in our private socket directory."""
    procs = list(getattr(engine, "_weight_cache_procs", []) or [])
    # A resumed controller has no Popen handles. Use the distinct ownership
    # marker in that case. Only trust a process group while its leader is
    # still our child, and signal each member by PID and birth time.
    if procs or not getattr(engine, "_ipc_orphans_checked", False):
        owner = engine.run_dir / "ipc" / "owner"
        identities = set(owned_processes(owner))
        groups = {p.pid for p in procs if p.poll() is None}
        if groups:
            for proc in pathlib.Path("/proc").glob("[0-9]*"):
                try:
                    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                    if int(fields[2]) in groups:
                        identities.add((int(proc.name), fields[19]))
                except (OSError, IndexError):
                    continue
        if identities:
            terminate_owned(owner, identities=identities)
            wait_for_exit(identities)
        for p in procs:
            p.wait(timeout=4)
        engine._ipc_orphans_checked = True
    private_dir = getattr(engine, "_weight_cache_dir", None)
    if private_dir:
        shutil.rmtree(private_dir, ignore_errors=True)
    engine._weight_cache_dir = None
    engine._weight_cache_procs = []
    engine._weight_cache_sig = None
    engine._weight_cache_ranks = {}


def _spawn(engine, launch, env, groups, tp, pp):
    # A short, mode-0700 directory avoids UNIX socket path limits and makes
    # --force unnecessary. Never adopt a socket left by another run.
    engine._weight_cache_dir = pathlib.Path(tempfile.mkdtemp(prefix="orsi-", dir="/tmp"))
    wc_env = dict(env, OPEN_RSI_V12_HOT_HOOK="0", **_templates(engine))
    # Distinct ownership marker. An ordinary worker shutdown must leave the
    # daemon alone, even though both inherit the same controller environment.
    wc_env["OPEN_RSI_V12_CMD_DIR"] = str(engine.run_dir / "ipc" / "owner")
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if key in wc_env:
            wc_env[key] = re.sub(r"expandable_segments\s*:\s*true", "expandable_segments:False",
                                 wc_env[key], flags=re.I)
    for index in range(groups):
        config = dict(launch)
        config.setdefault("model_path", str(engine.model_path))
        config["base_gpu_id"] = int(config.get("base_gpu_id") or 0) + index * tp * pp
        # The standalone launcher uses SGLang's own ServerArgs parser. Pass
        # all resolved flags, including revision, quantization and layout.
        argv = [engine.python_bin, "-m", "sglang.srt.weight_cache.daemon",
                *engine._launch_flags(config)]
        log_path = engine.run_dir / f"weight-cache-g{index}-{engine._generation_id}.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(argv, cwd=str(engine.engine_dir), env=wc_env,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        engine._weight_cache_procs.append(proc)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if engine._stop_requested.is_set():
            raise InterruptedError("Weight cache startup cancelled")
        if any(p.poll() is not None for p in engine._weight_cache_procs):
            raise IPCStartupError("weight daemon exited")
        ranks = rank_manifest(engine, tp, pp)
        if ranks:
            return ranks
        if len(list(engine._weight_cache_dir.glob("w_*.ready"))) >= groups * tp * pp:
            # Allow ready file writes to finish once. Do not wait minutes
            # for a version whose protocol cannot prove rank ownership.
            time.sleep(0.2)
            ranks = rank_manifest(engine, tp, pp)
            if not ranks:
                raise IPCStartupError("invalid daemon readiness")
            return ranks
        time.sleep(0.2)
    raise IPCStartupError("weight daemon readiness timed out")


def _templates(engine):
    base = str(engine._weight_cache_dir / "w_{device_uuid}")
    return {"SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE": base + ".sock",
            "SGLANG_WEIGHT_CACHE_READY_TEMPLATE": base + ".ready"}


def prepare(engine, launch, env):
    """After client exit, reuse a verified cache, rebuild, or load normally."""
    event = engine.last_weight_cache_event
    try:
        reason = bypass_reason(engine, launch) if engine._supports_sglang_ipc_weight_cache(launch) else "unsupported"
        tp = int(launch.get("tp_size") or 1)
        pp = int(launch.get("pp_size") or 1)
        groups = 1 if launch.get("enable_dp_attention") else int(launch.get("dp_size") or 1)
        step = int(launch.get("gpu_id_step") or 1)
        base = int(launch.get("base_gpu_id") or 0)
        if tp * pp * groups + base > engine.gpu_count or (step != 1 and pp * groups > 1):
            reason = "unsupported device mapping"
        if reason:
            event["reason"] = reason
            stop_daemons(engine)
            return False

        target = signature(engine, launch, env)
        if target == getattr(engine, "_weight_cache_sig", None):
            ranks = rank_manifest(engine, tp, pp)
            if not ranks or ranks != engine._weight_cache_ranks:
                raise IPCStartupError("stale daemon or rank mismatch")
            engine._weight_cache_mode = "hit"
            event["reason"] = "compatible"
        else:
            event["reason"] = "signature changed" if getattr(engine, "_weight_cache_sig", None) else "first load"
            stop_daemons(engine)
            engine._weight_cache_ranks = _spawn(engine, launch, env, groups, tp, pp)
            engine._weight_cache_shape = (tp, pp)
            engine._weight_cache_sig = target
            engine._weight_cache_mode = "rebuilt"
        engine._weight_cache_proof = engine.run_dir / "ipc" / engine._generation_id
        engine._weight_cache_proof.mkdir(mode=0o700, parents=True)
        env.update(_templates(engine), OPEN_RSI_IPC_PROOF_DIR=str(engine._weight_cache_proof))
        return True
    except InterruptedError:
        stop_daemons(engine)
        raise
    except (IPCStartupError, OSError, ValueError, SyntaxError, subprocess.SubprocessError) as exc:
        event["reason"] = str(exc) if isinstance(exc, IPCStartupError) else "IPC preflight unavailable"
        stop_daemons(engine)
        return False
