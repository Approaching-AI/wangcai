"""Cold SGLang startup with optional telemetry and generation-bound HTTP listeners."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from redrsi_serve import sglang_hot_hook as hook
from redrsi_serve.runtime import lifecycle


class ColdIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = e = lifecycle.EngineLifecycleMixin()
        e.run_dir = e.engine_dir = Path(tmp.name)
        e.cold_only = True
        e.engine_kind = "sglang"
        e.python_bin = sys.executable
        e._generation_id = "current"
        e.decode_host = ""
        e.peer_hosts = []
        e.candidate_runtime_launch = {}
        e._send_hook_cmd = Mock(side_effect=TimeoutError())
        self.identity = dict(hook_active=True, run_dir=tmp.name, generation="current")

    def test_backend_probe_failure_preserves_identity_and_readback(self):
        env = dict(OPEN_RSI_V12_CMD_DIR=str(self.engine.run_dir),
                   OPEN_RSI_ENGINE_GENERATION="current", OPEN_RSI_COLD_ONLY="1")
        with patch.dict(os.environ, env), patch.object(hook, "_write_rank0_status") as status, \
                patch.object(hook, "_resolved_runtime_launch", return_value={"cuda_graph_max_bs": 8}), \
                patch.object(hook, "_execution_capabilities", side_effect=AttributeError("missing")):
            self.assertTrue(hook._handle_orsi_command(SimpleNamespace(scheduler=None), {"action": "ping"}))
            info = status.call_args.args[1]
            self.assertEqual(info["observation_error"], "AttributeError")
            self.engine._send_hook_cmd = Mock(return_value=(True, info))
            self.engine._verify_cold_sglang()
            self.assertTrue(self.engine._hook_supported)
            self.assertEqual(self.engine.candidate_runtime_launch, {"single": {"cuda_graph_max_bs": 8}})

    def test_split_ping_does_not_need_unrelated_process_checks(self):
        e = self.engine
        e.decode_host = "peer"
        reported = {"prefill": {"chunked_prefill_size": 8192}, "decode": {"cuda_graph_max_bs": 8}}
        e._send_hook_cmd = Mock(return_value=(True, dict(self.identity, resolved_launch_by_stage=reported)))
        e._verify_cold_sglang(router=True)
        self.assertTrue(e._hook_supported)
        self.assertEqual(e.candidate_runtime_launch, reported)

    def test_stale_ping_fails_immediately_after_health_and_clears_old_readback(self):
        e = self.engine
        e.candidate_runtime_launch = {"single": {"cuda_graph_max_bs": 99}}
        e._stop_requested = threading.Event()
        e.stop_server = Mock()
        e.build_env = Mock(return_value={})
        e._ensure_weight_cache_daemon = Mock(return_value=False)
        e._launch_module_args = Mock(return_value=["fake-server"])
        e.launch_cfg, e.port, e.baseline_startup_sec = {}, 32100, 0
        e._send_hook_cmd = Mock(return_value=(True, dict(self.identity, generation="stale")))
        with patch.object(lifecycle.subprocess, "Popen", return_value=SimpleNamespace(poll=lambda: None)), \
                patch.object(lifecycle, "_resolve_engine_hook", return_value=Mock(return_value=True)), \
                patch.object(lifecycle.time, "sleep", side_effect=AssertionError("swallowed identity error")), \
                patch.object(lifecycle, "_verify_cold_listener") as fallback:
            with self.assertRaisesRegex(lifecycle.ColdWorkerIdentityError, "another run or generation"):
                e.start_or_restart_server()
        fallback.assert_not_called()
        self.assertEqual(e.candidate_runtime_launch, {})
        self.assertTrue(e._server_dirty)

    def listener(self, generation="current"):
        env = dict(os.environ, OPEN_RSI_V12_CMD_DIR=str(self.engine.run_dir),
                   OPEN_RSI_ENGINE_GENERATION=generation)
        proc = subprocess.Popen([sys.executable, "-c", """
import socket, time
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
sock.listen()
print(sock.getsockname()[1], flush=True)
time.sleep(30)
"""], env=env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.terminate)
        with proc.stdout:
            return proc, int(proc.stdout.readline())

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_broken_hook_requires_current_generation_and_socket_owner(self):
        e = self.engine
        e.proc, e.port = self.listener()
        e._verify_cold_sglang()
        self.assertFalse(e._hook_supported)
        self.assertEqual(e.candidate_runtime_launch, {})
        stale, e.port = self.listener(generation="old")
        with self.assertRaisesRegex(lifecycle.ColdWorkerIdentityError, "listening socket"):
            e._verify_cold_sglang()
        e.proc = stale
        e.disable_hot_runtime = True
        with self.assertRaisesRegex(lifecycle.ColdWorkerIdentityError, "generation mismatch"):
            e._verify_cold_sglang()

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_missing_split_ping_checks_remote_decoder_and_local_router(self):
        e = self.engine
        e.decode_host = "peer"
        e._send_hook_cmd = Mock(return_value=(False, {}))
        e._run_decode_ssh = lambda cmd, **kw: subprocess.run(shlex.split(cmd), capture_output=True, text=True, **kw)
        e.proc, e.prefill_port = self.listener()
        decoder, e.decode_port = self.listener()
        e.router_proc, e.port = self.listener()
        pid_file = e.run_dir / "decode_worker.pid"
        pid_file.write_text(str(decoder.pid))
        e._verify_cold_sglang(router=True)
        self.assertFalse(e._hook_supported)
        e.port = e.prefill_port
        with self.assertRaisesRegex(lifecycle.ColdWorkerIdentityError, "router identity"):
            e._verify_cold_sglang(router=True)
        pid_file.write_text(str(e.proc.pid))
        with self.assertRaisesRegex(lifecycle.ColdWorkerIdentityError, "decode identity"):
            e._verify_cold_sglang()
