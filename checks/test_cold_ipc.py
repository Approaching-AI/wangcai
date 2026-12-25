"""CPU-only regression checks for IPC ownership, worker replacement and recovery.

The fixtures implement a local ping socket and a loader reporting dummy
identities. No model, external server, accelerator or SGLang install is used.
"""

import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from redrsi_serve.engine_taxonomy import patch_sglang_weight_cache
from redrsi_serve.runtime import weight_cache
from redrsi_serve.runtime.lifecycle import EngineLifecycleMixin


_DAEMON = r"""
import os, socket, pathlib, pickle, struct, sys
assert os.environ["OPEN_RSI_COLD_ONLY"] == "1"
assert os.environ["OPEN_RSI_V12_CMD_DIR"].endswith("/ipc/owner")
assert os.environ["OPEN_RSI_V12_HOT_HOOK"] == "0"
assert "--revision" in sys.argv and "--fp8-gemm-backend" in sys.argv
assert "--force" not in sys.argv
name = "GPU-1"
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.bind(os.environ["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"].format(device_uuid=name))
s.listen()
path = pathlib.Path(os.environ["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"].format(device_uuid=name))
cfg = {"tp_rank": 0, "pp_rank": 0, "tp_size": 1, "pp_size": 1}
path.write_text(f"pid={os.getpid()}\nconfig={cfg}\n")
while True:
    c, _ = s.accept()
    with c:
        c.recv(1024)
        reply = pickle.dumps(dict(status="ok"), protocol=pickle.HIGHEST_PROTOCOL)
        c.sendall(struct.pack("!I", len(reply)) + reply)
"""


_LOADER = '''
class Loader:
    weight_cache_mode = "client"

    def _start_daemon_liveness_watchdog(self, pid):
        pass

    def _fallback_load(self, model_config, device_config):
        return "draft"

    def load_model(
        self, *, model_config, device_config
    ):
        cache_data = device_config
        if cache_data is None:
            if self.weight_cache_mode == "daemon":
                raise RuntimeError("daemon unavailable")
            return self._fallback_load(model_config, device_config)
        self._start_daemon_liveness_watchdog(cache_data.get("pid"))
        return "mapped"
'''


_WORKER = """
import os, pathlib, sys, time
from sglang.srt.weight_cache.ipc_loader import Loader
root = pathlib.Path(os.environ["OPEN_RSI_V12_CMD_DIR"])
generation = os.environ["OPEN_RSI_ENGINE_GENERATION"]
assert os.environ["OPEN_RSI_COLD_ONLY"] == "1"
assert generation in os.environ["PYTHONPYCACHEPREFIX"]
assert "--revision" in sys.argv and "--fp8-gemm-backend" in sys.argv
with (root / "starts").open("a") as f:
    print("client" if "client" in sys.argv else "full", file=f)
if "OPEN_RSI_IPC_PROOF_DIR" in os.environ:
    path = pathlib.Path(os.environ["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"].format(device_uuid="GPU-1"))
    pid = int(path.read_text().splitlines()[0].split("=")[1])
    data = dict(pid=pid, config=dict(tp_rank=0, pp_rank=0))
    loader = Loader()
    loader.socket_path = str(path.with_suffix(".sock"))
    if (root / "failure").exists():
        data = None
    if not (root / "missing").exists():
        assert loader.load_model(model_config=None, device_config=data) == "mapped"
else:
    assert "client" not in sys.argv
(root / generation).touch()
time.sleep(30)
"""


class _Engine(EngineLifecycleMixin):
    cold_only = True
    _generation_id = ""
    _vllm_control_enabled = False
    _cli_schema_cache = {"weight_cache_mode": {"type": "str"}}
    accelerator_profile = {"vendor": "nvidia"}
    engine_kind = "sglang"
    gpu_count = 1
    port = 9999
    decode_host = ""
    peer_hosts = []
    env_overrides = {}

    def __init__(self, root):
        self.run_dir = root
        self.engine_dir = root / "engine"
        self.csrc_build_dir = root / "csrc"
        self.hook_dir = root / "hook"
        self.model_path = root / "model"
        self.model_path.mkdir()
        (self.model_path / "config.json").write_text("{}")
        self.launch_cfg = dict(model_path=str(self.model_path), tp_size=1, revision="rev1",
                               fp8_gemm_backend="auto", chunked_prefill_size=2048, max_prefill_tokens=2048)
        self._stop_requested = threading.Event()
        self.python_bin = sys.executable
        self.baseline_startup_sec = 0
        self._native_environment = {"PATH": os.environ["PATH"]}

    def _launch_module_args(self):
        return [sys.executable, "worker.py"]

    def _send_hook_cmd(self, payload, **kwargs):
        if payload["action"] != "ping":
            raise AssertionError("unexpected mutation")
        return True, dict(hook_active=True, run_dir=str(self.run_dir), generation=self._generation_id)

    def health(self, *args, **kwargs):
        if not (self.run_dir / self._generation_id).exists():
            raise OSError("not ready")


@unittest.skipUnless(sys.platform == "linux" and hasattr(socket, "SO_PEERCRED"), "Linux IPC required")
class ColdIPCTest(unittest.TestCase):
    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=test@invalid.local", *args],
                       cwd=self.engine.engine_dir, check=True, capture_output=True)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = engine = _Engine(pathlib.Path(folder.name))
        self.addCleanup(engine.stop_server)
        wc = engine.engine_dir / "sglang/srt/weight_cache"
        wc.mkdir(parents=True)
        # Ensure the fixture wins import resolution on hosts with SGLang installed.
        for package in (wc, wc.parent, wc.parent.parent):
            (package / "__init__.py").touch()
        (wc / "daemon.py").write_text(_DAEMON)
        self.loader = wc / "ipc_loader.py"
        self.loader.write_text(_LOADER)
        patch_sglang_weight_cache(engine.engine_dir)
        self.assertEqual(patch_sglang_weight_cache(engine.engine_dir)["patched_files"], [])
        (engine.engine_dir / "worker.py").write_text(_WORKER)
        self.op = wc.parent / "layers/test.py"
        self.op.parent.mkdir()
        self.op.write_text("def forward(x): return x + 1")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-qm", "init")
        for mocked in (patch("redrsi_serve.runtime.lifecycle._find_cuda_compat", return_value=""),
                       patch("redrsi_serve.runtime.lifecycle._resolve_engine_hook", return_value=engine.health),
                       patch.dict(os.environ, OPEN_RSI_DISABLE_WEIGHT_CACHE_DAEMON="0", REDRSI_FIRST_BOOT_TIMEOUT_S="8")):
            mocked.start()
            self.addCleanup(mocked.stop)

    def boot(self, mode):
        self.engine.start_or_restart_server()
        event = self.engine.last_weight_cache_event
        self.assertEqual(event["mode"], mode, event)
        self.assertTrue(event["ready"])
        self.assertEqual(event["rank_count"], int(mode != "full"))

    def test_worker_generation_and_daemon_reuse(self):
        engine = self.engine
        self.boot("rebuilt")
        client, owner = engine.proc, engine._weight_cache_procs[0]
        generation = engine._generation_id
        engine.launch_cfg.update(max_running_requests=123, cuda_graph_bs_decode=[1, 2, 4])
        self.op.write_text("def forward(x): return x + 2")
        self.boot("hit")
        self.assertIsNotNone(client.poll())
        self.assertIs(engine._weight_cache_procs[0], owner)
        self.assertNotEqual(generation, engine._generation_id)
        engine.launch_cfg["revision"] = "rev2"
        self.boot("rebuilt")
        self.assertIsNotNone(owner.poll())
        engine.launch_cfg["weight_cache_mode"] = "off"
        self.boot("full")
        self.assertFalse(engine._weight_cache_procs)

    def test_loader_error_and_missing_proof_retry_exactly_once(self):
        engine = self.engine
        for flag in ("failure", "missing"):
            (engine.run_dir / flag).touch()
            self.boot("full")
            self.assertFalse(engine._weight_cache_procs)
            (engine.run_dir / flag).unlink()
        self.assertEqual((engine.run_dir / "starts").read_text().splitlines(), ["client", "full"] * 2)
        self.boot("rebuilt")
        engine._weight_cache_procs[0].kill()
        engine._weight_cache_procs[0].wait(timeout=3)
        self.boot("full")
        self.assertIn("stale", engine.last_weight_cache_event["reason"])

    def test_inherited_weight_mutations_and_signature(self):
        e = self.engine
        self.assertEqual(weight_cache.bypass_reason(e, e.launch_cfg), "")
        self.op.write_text("def forward(x): return x.zero_()")
        self.assertTrue(weight_cache.bypass_reason(e, e.launch_cfg))
        self.assertFalse(weight_cache._pure_forward_changes(
            "def forward(x): return x", "def forward(x): return F.silu(x, True)"))
        self.git("commit", "-qam", "accepted")
        self.assertTrue(weight_cache.bypass_reason(e, e.launch_cfg))
        self.op.write_text("def forward(x): return x + 1")
        self.assertFalse(weight_cache.bypass_reason(e, e.launch_cfg))
        e._ipc_has_native_extension = True
        self.assertTrue(weight_cache.bypass_reason(e, e.launch_cfg))
        before = weight_cache.signature(e, e.launch_cfg, {})
        for k in ("revision", "fp8_gemm_backend", "fp8_gemm_runner_backend", "attn_cp_size", "moe_dense_tp_size", "gpu_id_step"):
            self.assertNotEqual(before, weight_cache.signature(e, {**e.launch_cfg, k: 2}, {}))
        self.assertNotEqual(before, weight_cache.signature(e, e.launch_cfg, {"CUDA_VISIBLE_DEVICES": "1"}))
        (e.model_path / "shard.safetensors").touch()
        self.assertNotEqual(before, weight_cache.signature(e, e.launch_cfg, {}))

    def test_draft_uses_disk_and_unpatched_loader_bypasses_ipc(self):
        ns = {}
        exec(self.loader.read_text(), ns)
        with patch.dict(os.environ, OPEN_RSI_IPC_PROOF_DIR=str(self.engine.run_dir)):
            draft = types.SimpleNamespace(is_draft_model=True)
            self.assertEqual(ns["Loader"]().load_model(model_config=draft, device_config=None), "draft")
        self.loader.write_text(_LOADER)
        self.assertIn("unsupported", weight_cache.bypass_reason(self.engine, self.engine.launch_cfg))


if __name__ == "__main__":
    unittest.main()
