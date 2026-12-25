"""Exercise the cold evaluator with a real temporary Git checkout and CPU-only worker doubles."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from redrsi_serve import run, sglang_hot_hook
from redrsi_serve.board import CudaExtensionSpec, FileEdit, PatchRequest
from redrsi_serve.cold_runtime import activate_extensions, effective_updates, extension_key, merge_launch
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver
from redrsi_serve.direct_goal import DirectGoalRunner


def sample(latency=50, error_rate=0.0):
    return {"latency_ms": latency, "output_tok_s": 100, "error_rate": error_rate}


class ColdTransaction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        e = self.engine = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir = pathlib.Path(tmp.name)
        e.engine_dir = e.run_dir / "engine"
        e.engine_dir.mkdir()
        self.source = e.engine_dir / "scheduler.py"
        self.source.write_text("x = 1\n")
        for args in (("init", "-q"), ("config", "user.name", "Cold test"),
                     ("config", "user.email", "test@example.invalid"), ("add", "."),
                     ("commit", "-qm", "base")):
            subprocess.run(["git", *args], cwd=e.engine_dir, check=True)
        self.base = e.current_git_head()
        e.cold_only = e._hook_supported = True
        e._server_dirty = e.disable_hot_runtime = False
        e.engine_kind = "sglang"
        e.peer_hosts, e.decode_host = [], ""
        e.accelerator_profile = {}
        e.model_introspection = {}
        e.launch_cfg = {"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}
        e.prefill_overrides, e.decode_overrides, e.env_overrides = {}, {}, {}
        e.accepted_runtime_launch = {}
        e.python_bin = sys.executable
        e.best_wave_ms, e.best_probe_ms = 50, 10
        e.golden_probe_inputs = e.golden_speed_inputs = [[1]] * 4
        e.speed_concurrency = 2
        e.slo_contract = {"max_error_rate": 0}
        self.calls, self.launches = [], []

        def stop(*, keep_weight_cache):
            self.assertTrue(keep_weight_cache)
            self.calls.append("stop")
            e._server_dirty = True

        def start():
            self.calls.append("start")
            self.launches.append(dict(e.launch_cfg))
            e.last_weight_cache_event = {"mode": "hit", "generation": len(self.launches), "ready": True}
            e._server_dirty = False

        def observe(command, **kwargs):
            self.calls.append(command["action"])
            return True, {"resolved_launch": dict(e.launch_cfg)}

        e._send_hook_cmd = observe
        e.stop_server, e.start_or_restart_server = stop, start
        e._run_golden_accuracy = lambda **kw: self.calls.append("golden") or (True, "pass", None, None)
        e._run_speed_subset = lambda *a, **kw: self.calls.append("warmup") or sample()
        e._run_probe_once = lambda: self.calls.append("probe") or sample(1000)
        e._run_matched_wave_screen = lambda: self.calls.append("wave") or sample()
        e._run_speed_once = lambda: self.calls.append("full") or sample(99)
        activate_extensions(e, {})

    def request(self, **kw):
        return PatchRequest("r", "agent", "schedule", "scope", "test", declared_eval_tier="hot_fast", **kw)

    def evaluate(self, req=None):
        if req is None:
            req = self.request(edits=[FileEdit("scheduler.py", "x", "1", "2")])
        sources = {"scheduler.py": "x = 2\n"} if req.edits else {}
        return self.engine.apply_verify_and_commit_or_revert(req, sources, 100)

    def test_source_then_launch_start_fresh_generations_without_counters(self):
        e = self.engine
        res = self.evaluate()
        self.assertTrue(res["accepted"], res)
        self.assertNotEqual(self.base, res["git_commit"])
        self.assertEqual(self.calls, ["stop", "start", "golden", "warmup", "probe", "wave", "wave", "full", "ping"])
        self.assertEqual(self.source.read_text(), "x = 2\n")
        self.assertNotIn("dead_code_warning", res["eval_telemetry"])
        self.calls.clear()
        req = self.request(launch_updates={"chunked_prefill_size": 16384}, recapture_decode_graph=True)
        fingerprint = req.normalized_fingerprint()
        res = self.evaluate(req)
        self.assertTrue(res["accepted"], res)
        self.assertEqual(self.calls, ["stop", "start", "golden", "probe", "warmup", "full", "ping"])
        self.assertEqual(req.normalized_fingerprint(), fingerprint)
        self.assertIsNone(req.recapture_decode_graph)
        self.assertEqual(res["apply_mode"], "structural_reload")
        self.assertEqual(res["eval_telemetry"]["resolved_eval_tier"], "cold_restart")
        self.assertEqual(res["eval_telemetry"]["weight_cache"]["generation"], 2)
        self.assertEqual(self.launches[-1], {"chunked_prefill_size": 16384, "max_prefill_tokens": 16384})
        self.assertEqual(json.loads((e.engine_dir / "orsi_accepted_launch.json").read_text()), self.launches[-1])

    def test_rejection_restores_accepted_source_launch_and_extension(self):
        e = self.engine
        ext = CudaExtensionSpec("my_kernel", "code")
        def build(spec):
            out = e.run_dir / "csrc_ext" / "builds" / extension_key(spec)
            out.mkdir(parents=True)
            (out / "my_kernel.so").write_text(spec.cuda_source)
        build(ext)
        first = self.evaluate(self.request(cuda_extension=ext, env_updates={"X": "1"}))
        self.assertTrue(first["accepted"], first)
        second_ext = CudaExtensionSpec("my_kernel", "candidate")
        build(second_ext)
        e._run_speed_once = lambda: sample(99.9)
        result = self.evaluate(self.request(launch_updates={"chunked_prefill_size": 4096},
                                           cuda_extension=second_ext, env_updates={"X": "2"},
                                           edits=[FileEdit("scheduler.py", "x", "1", "2")]))
        self.assertFalse(result["accepted"])
        self.assertFalse(result["eval_telemetry"].get("execution_failure"))
        self.assertEqual(self.calls[-1], "stop")
        self.assertTrue(e._server_dirty)
        self.assertEqual(e.launch_cfg["chunked_prefill_size"], 8192)
        self.assertEqual(e.env_overrides, {"X": "1"})
        self.assertEqual(self.source.read_text(), "x = 1\n")
        self.assertEqual((e.csrc_build_dir / "my_kernel.so").read_text(), "code")
        self.assertEqual(e.current_git_head(), first["git_commit"])
        self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=e.engine_dir), b"")

    def test_screening_keeps_real_rejections_and_isolates_transport_failures(self):
        e = self.engine
        for attr, response, failure, gate in [
            ("_run_golden_accuracy", (False, "mismatch", None, None), False, "accuracy"),
            ("_run_golden_accuracy", (False, "HTTP error: refused", None, None), True, "accuracy"),
            ("_run_golden_accuracy", (False, "golden HTTP failure: timeout", None, None), True, "accuracy"),
            ("_run_golden_accuracy", (False, "candidate logprobs are unavailable", None, None), True, "accuracy"),
            ("_run_probe_once", sample(error_rate=1), False, "fast_probe"),
            ("_run_matched_wave_screen", sample(51), False, "matched_wave_screen"),
            ("_run_speed_once", sample(0), True, "full_benchmark"),
            *[(method, {**sample(error_rate=1), "client_telemetry": {"error_types": {"TimeoutError": 1}}},
               True, phase) for method, phase in (("_run_probe_once", "fast_probe"),
                                                  ("_run_matched_wave_screen", "matched_wave_screen"),
                                                  ("_run_speed_once", "full_benchmark"))]
        ]:
            with self.subTest(gate=gate, failure=failure), patch.object(e, attr, return_value=response):
                result = self.evaluate()
                tel = result["eval_telemetry"]
                self.assertFalse(result["accepted"])
                self.assertEqual(bool(tel.get("execution_failure")), failure, result)
                self.assertIn(gate, tel["phases_sec"])
                if gate != "full_benchmark":
                    self.assertNotIn("full_benchmark", tel["phases_sec"])
                self.assertEqual(self.source.read_text(), "x = 1\n")
                self.assertEqual(e.current_git_head(), self.base)
                self.assertTrue(e._server_dirty)

    def test_startup_and_rollback_failure_reported_together(self):
        e = self.engine
        e.start_or_restart_server = Mock(side_effect=TimeoutError("service startup"))
        e.stop_server = Mock(side_effect=[None, RuntimeError("worker still alive")])
        result = self.evaluate()
        tel = result["eval_telemetry"]
        self.assertTrue(tel["execution_failure"])
        self.assertEqual(tel["failed_phase"], "cold_restart")
        self.assertIn("worker still alive", tel["rollback_error"])
        self.assertEqual(self.source.read_text(), "x = 1\n")

    def test_implicit_limits_explicit_overrides_and_stages(self):
        e = self.engine
        e.launch_cfg = {}
        e._cli_schema_cache = {"cuda_graph_max_bs_decode": {}, "cuda_graph_bs_decode": {}}
        e.accepted_runtime_launch = {"single": {"max_prefill_tokens": 8192, "cuda_graph_max_bs_decode": 16}}
        propose = lambda **kw: effective_updates(e, self.request(launch_updates=kw)).launch_updates
        self.assertEqual(propose(chunked_prefill_size=16384)["max_prefill_tokens"], 16384)
        self.assertEqual(propose(chunked_prefill_size=16384, max_prefill_tokens=8192)["max_prefill_tokens"], 8192)
        self.assertEqual(propose(max_running_requests=22)["cuda_graph_bs_decode"], [1, 2, 4, 8, 16, 22])
        self.assertEqual(propose(cuda_graph_bs=[1, 4])["cuda_graph_max_bs_decode"], 4)
        self.assertTrue(e.is_effective_noop(self.request(launch_updates={"max_prefill_tokens": 8192})))
        e.decode_host = "decode"
        e.prefill_overrides = {"chunked_prefill_size": 2048, "max_prefill_tokens": 4096}
        e.decode_overrides = {"chunked_prefill_size": 1024}
        req = self.request(launch_updates={"chunked_prefill_size": 8192}, decode_launch_updates={"chunked_prefill_size": 512})
        self.assertFalse(e.is_effective_noop(req))
        actual = effective_updates(e, req)
        self.assertEqual(merge_launch(e.prefill_overrides, actual.prefill_launch_updates), {"max_prefill_tokens": 8192})
        self.assertEqual(merge_launch(e.decode_overrides, actual.decode_launch_updates), {"chunked_prefill_size": 512})

    def test_independent_stage_limits_and_symmetric_pool(self):
        e = self.engine
        e.decode_host = "decode"
        e.prefill_overrides = {"max_prefill_tokens": 32768}
        req = self.request(launch_updates={"chunked_prefill_size": 16384})
        proposed = effective_updates(e, req)
        self.assertEqual(merge_launch(e.prefill_overrides, proposed.prefill_launch_updates),
                         {"max_prefill_tokens": 32768})
        decode_prefill = self.request(decode_launch_updates={"chunked_prefill_size": 4096})
        self.assertTrue(e.is_effective_noop(decode_prefill))
        e.launch_cfg["disaggregation_mode"] = "dp_pool"
        self.assertFalse(e.is_effective_noop(decode_prefill))

    def test_mutation_commands_blocked_at_both_ends(self):
        with patch.dict(os.environ, {"OPEN_RSI_COLD_ONLY": "1"}), patch.object(sglang_hot_hook, "_write_rank0_status") as reply:
            for action in ("hot_code", "hot_sched", "commit", "revert", "reset_stats", "freeze_stats", "get_stats"):
                cmd = {"action": action}
                with self.assertRaises(RuntimeError):
                    ResidentSGLangEngine._send_hook_cmd(self.engine, cmd)
                self.assertFalse(sglang_hot_hook._handle_orsi_command(SimpleNamespace(scheduler=None), cmd))
                self.assertFalse(reply.call_args.args[1]["ok"])

    def test_cli_preserves_old_history_and_rejects_hot_only_flags(self):
        directory = str(self.engine.run_dir)
        parser = run._build_parser()
        for option in (["--run-dir", directory], ["--weight-resident-only"],
                       ["--launch-json", '{"weight_cache_mode":"client"}']):
            with self.assertRaises(ValueError):
                run.cmd_start(parser.parse_args(["start", "--model", directory, *option]))
        board = self.engine.run_dir / "shared_board.json"
        board.write_text('{"current_commit":"legacy"}')
        with self.assertRaisesRegex(ValueError, "cold-only"):
            run.cmd_start(parser.parse_args(["start", "--model", directory, "--resume-dir", directory]))
        self.assertEqual(json.loads(board.read_text()), {"current_commit": "legacy"})

    def test_resume_validates_parent_and_external_pack_before_board_publish(self):
        e = self.engine
        e.model_path = e.run_dir / "checkpoint"
        e.topology_summary = "test hardware"
        e.reference_pack = str(e.run_dir / "external.json")
        e.reference_pack_sha256 = "frozen"
        board = SimpleNamespace(base_commit=self.base, current_commit=self.base,
                                current_launch=e.launch_cfg, engine_internal_only=False)
        snapshot = e.run_dir / "shared_board.json"
        snapshot.write_text(json.dumps({**vars(board), "baseline_tok_s": 1, "evaluation_mode": "cold_only"}))
        args = run._build_parser().parse_args(["start", "--model", str(e.model_path), "--bootstrap-only"])
        run._write_search_protocol(e, args, board, None)
        e.reference_pack = ""
        with patch.object(run, "load_pack", return_value="frozen") as load:
            saved = run._validate_resume(e, args)
            load.assert_called_with(e, str(e.run_dir / "external.json"))
            self.assertNotIn("search_started_ts", saved)
            args.bootstrap_only = False
            args.max_minutes = 5
            run._write_search_protocol(e, args, board, saved)
            saved = run._validate_resume(e, args)
            original = saved["search_started_ts"]
            args.max_minutes = 7
            run._write_search_protocol(e, args, board, saved)
            saved = run._validate_resume(e, args)
            self.assertEqual(saved["search_started_ts"], original)
            self.assertEqual(saved["search_budget_minutes"], 5)
            self.assertEqual(saved["resume_budget_minutes"], 7)
            raw = snapshot.read_bytes()
            load.return_value = "wrong"
            with self.assertRaisesRegex(ValueError, "reference pack"):
                run._validate_resume(e, args)
            self.source.write_text("x = 3")
            with self.assertRaisesRegex(RuntimeError, "modified engine"):
                run._validate_resume(e, args)
            self.assertEqual(snapshot.read_bytes(), raw)

    def test_feedback_survives_resume_without_reviving_legacy_bans(self):
        e = self.engine
        evolver = WorkflowAndFleetEvolver(e.run_dir, cold_only=True)
        evolver.record_attempt_outcome(agent_id="agent", role="schedule", accepted=False, speedup_pct=0,
                                       after_tok_s=None, target_scope="x", reject_reason="slow",
                                       eval_telemetry={}, current_commit=self.base)
        loaded = WorkflowAndFleetEvolver(e.run_dir, cold_only=True)
        self.assertEqual(loaded.agent_stats["agent"]["consecutive_rejects"], 1)
        self.assertFalse(loaded.dead_symbols)
        board = SimpleNamespace(run_dir=e.run_dir, cold_only=True)
        runner = DirectGoalRunner("a", Mock(), Mock(), board, e.engine_dir)
        (runner.root / "00002-proposal.json").write_text('{"action": "submit"}')
        (runner.root / "00002-result.json").write_text('{"execution_failure": true}')
        (runner.root / "00003-proposal.json").write_text('{}')
        restored = DirectGoalRunner("a", Mock(), Mock(), board, e.engine_dir)
        self.assertEqual(restored.step, 3)
        self.assertEqual(restored.history[0]["result"], {"execution_failure": True})

    def test_failed_observation_does_not_skip_the_next_change(self):
        e = self.engine
        e.accepted_runtime_launch = {"single": {"chunked_prefill_size": 4096}}
        e._send_hook_cmd = Mock(return_value=(False, {}))
        e.refresh_accepted_runtime_launch()
        self.assertFalse(e.is_effective_noop(self.request(launch_updates={"chunked_prefill_size": 4096})))

    def test_retained_service_stops_clients_before_daemon(self):
        root = self.engine.run_dir
        with patch("redrsi_serve.run.owned_processes", return_value=[(10, "1")]), \
             patch("redrsi_serve.run.terminate_owned") as terminate, \
             patch("redrsi_serve.runtime.weight_cache.wait_for_exit") as exited, \
             patch("redrsi_serve.run.fcntl.flock") as flock:
            run._stop_retained_workers(root)
            self.assertEqual([call.args[0] for call in terminate.call_args_list], [root, root / "ipc" / "owner"])
            self.assertEqual(exited.call_count, 2)
            flock.side_effect = BlockingIOError
            run._stop_retained_workers(root)
            self.assertEqual(terminate.call_count, 2)
