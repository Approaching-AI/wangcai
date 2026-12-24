"""CPU regression cases for failed candidates, worker health and resume evidence."""

import json
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

from checks import test_cold_runtime as fixtures
from redrsi_serve import run
from redrsi_serve.board import FileEdit, SharedOptimizationBoard
from redrsi_serve.direct_goal import DirectGoalRunner
from redrsi_serve.runtime.weight_cache import IPCStartupError


class ColdFailureTests(unittest.TestCase):
    def setUp(self):
        self.tx = fixtures.ColdTransaction()
        self.addCleanup(self.tx.doCleanups)
        self.tx.setUp()
        self.engine = e = self.tx.engine
        self.board = SharedOptimizationBoard(e.run_dir, "model", "cpu", 1, cold_only=True,
                                             max_consecutive_no_gain=1)
        self.board.set_baseline(self.tx.base, 100, 100, e.launch_cfg, {})

    def test_rejected_observations_cannot_reach_accepted_profile(self):
        e = self.engine
        e.latest_full_workload_observation = {"worker": "accepted"}
        e.latest_agent_session_breakdown = {"session": "accepted"}

        def measure():
            e.latest_full_workload_observation = {"worker": "candidate"}
            e.latest_agent_session_breakdown = {"session": "candidate"}
            return fixtures.sample(110)

        e._run_speed_once = measure
        self.assertFalse(self.tx.evaluate()["accepted"])
        self.assertEqual(e.latest_full_workload_observation, {"worker": "accepted"})
        self.assertEqual(e.latest_agent_session_breakdown, {"session": "accepted"})

    @patch("redrsi_serve.engine._http_json", return_value={})
    def test_timeout_is_a_real_slo_rejection_only_with_a_healthy_candidate(self, health):
        e = self.engine
        e.proc, e.port = Mock(), 12345
        timeout = {**fixtures.sample(error_rate=1), "client_telemetry": {"error_types": {"TimeoutError": 1}}}
        for method in ("_run_probe_once", "_run_matched_wave_screen", "_run_speed_once"):
            with self.subTest(method=method), patch.object(e, method, return_value=timeout):
                e.proc.poll.return_value = None
                health.side_effect = None
                res = self.tx.evaluate()
                self.assertFalse(res["accepted"])
                self.assertIn("SLO", res["reject_reason"])
                self.assertFalse(res["eval_telemetry"].get("execution_failure"))
                health.side_effect = TimeoutError()
                self.assertTrue(self.tx.evaluate()["eval_telemetry"]["execution_failure"])
                health.reset_mock()
                e.proc.poll.return_value = 1
                self.assertTrue(self.tx.evaluate()["eval_telemetry"]["execution_failure"])
                health.assert_not_called()

    @patch("redrsi_serve.engine._http_json", return_value={})
    @patch("redrsi_serve.runtime.weight_cache.verify_mapping", side_effect=IPCStartupError("lost daemon"))
    def test_timeout_with_a_lost_mapping_has_no_verdict(self, mapping, health):
        e = self.engine
        e.proc, e.port, e._weight_cache_ranks = Mock(), 12345, [1]
        e.proc.poll.return_value = None
        e._run_probe_once = lambda: {**fixtures.sample(error_rate=1),
                                     "client_telemetry": {"error_types": {"TimeoutError": 1}}}
        self.assertTrue(self.tx.evaluate()["eval_telemetry"]["execution_failure"])
        mapping.assert_called_once_with(e)
        health.assert_not_called()

    def test_startup_parser_error_can_be_repaired_without_a_gpu_loss(self):
        req = self.tx.request(launch_updates={"chunked_prefill_size": 1024})
        self.engine.start_or_restart_server = Mock(side_effect=RuntimeError(
            "Engine exited during startup: error: argument --chunked-prefill-size: invalid choice: '1024'"))
        result = self.tx.evaluate(req)
        self.assertEqual(result["apply_mode"], "startup_reject")
        record = self.board.record_attempt(req, **result)
        self.assertIn("--chunked-prefill-size", record.reject_reason)
        self.assertTrue(self.board.check_duplicate(req))
        self.assertIsNone(self.board.check_duplicate(self.tx.request(launch_updates={"chunked_prefill_size": 2048})))
        self.assertFalse(self.board.should_stop()[0])
        self.assertEqual(self.board.consecutive_gpu_no_gain, 0)
        future = Future()
        future.set_result(record)
        agent = DirectGoalRunner("direct", Mock(), Mock(), self.board, self.engine.engine_dir)
        agent.llm.chat_json_with_stats.return_value = ({"action": "submit", "launch_updates": req.launch_updates}, 0, 0)
        agent.scheduler.submit.return_value = future
        agent.run_one_workflow_round(threading.Event())
        feedback = agent.history[-1]["result"]
        self.assertEqual(feedback["outcome"], "revise_candidate")
        self.assertNotIn("speedup_pct", feedback)

    def test_startup_source_error_requires_a_changed_line(self):
        e = self.engine
        reason = "NameError: name 'missing' is not defined"
        e.start_or_restart_server = Mock(side_effect=RuntimeError("Engine exited during startup: " + reason))
        log = e.run_dir / "candidate.log"
        e.hook_dir = e.run_dir / "hook_site"
        e._active_log_paths = [log]
        req = self.tx.request(edits=[FileEdit("scheduler.py", "x", "1", "missing()")])
        for line, mode in ((9, "structural_reload"), (1, "startup_reject")):
            log.write_text(f'Traceback (most recent call last):\n  File "{self.tx.source}", line {line}\n{reason}')
            result = e.apply_verify_and_commit_or_revert(req, {"scheduler.py": "x = missing()\n"}, 100)
            self.assertEqual(result["apply_mode"], mode)
            self.assertEqual(bool(result["eval_telemetry"].get("execution_failure")), mode != "startup_reject")
            self.assertEqual(self.tx.source.read_text(), "x = 1\n")

    def test_infrastructure_and_unrelated_startup_errors_remain_retryable(self):
        req = self.tx.request(launch_updates={"chunked_prefill_size": 1024})
        for error in (IPCStartupError("daemon unavailable"), TimeoutError("startup"),
                      RuntimeError("Engine exited during startup: ModuleNotFoundError: driver"),
                      RuntimeError("error: unrecognized arguments: --different-option")):
            with self.subTest(error=error):
                self.engine.start_or_restart_server = Mock(side_effect=error)
                result = self.tx.evaluate(req)
                self.assertTrue(result["eval_telemetry"]["execution_failure"])
                self.board.record_attempt(req, **result)
                self.assertIsNone(self.board.check_duplicate(req))
                self.assertFalse(self.board.should_stop()[0])

    def protocol(self):
        e = self.engine
        e.model_path, e.topology_summary = e.run_dir / "model", "cpu"
        e.reference_pack, e.reference_pack_sha256 = str(e.run_dir / "external.json"), "frozen"
        args = run._build_parser().parse_args(["start", "--model", str(e.model_path)])
        run._write_search_protocol(e, args, self.board, None)
        return args

    @patch("redrsi_serve.run.load_pack", return_value="frozen")
    def test_resume_rejects_untracked_launch_and_stage_files_even_if_ignored(self, load):
        e = self.engine
        args = self.protocol()
        (e.engine_dir / ".gitignore").write_text("orsi_accepted_*.json\n")
        for name in ("orsi_accepted_launch.json", "orsi_accepted_stage_overrides.json"):
            file = e.engine_dir / name
            file.write_text("not valid JSON")
            with self.assertRaisesRegex(RuntimeError, "unverified engine metadata"):
                run._validate_resume(e, args)
            file.unlink()
        load.assert_not_called()

    @patch("redrsi_serve.run.load_pack", return_value="frozen")
    def test_resume_with_committed_launch_and_stage_metadata(self, load):
        args = self.protocol()
        req = self.tx.request(launch_updates={"chunked_prefill_size": 1024})
        result = self.tx.evaluate(req)
        self.assertTrue(result["accepted"])
        result.pop("probe_ms")
        self.board.record_attempt(req, **result)
        run._validate_resume(self.engine, args)
        load.assert_called_once()

    @patch("redrsi_serve.run.load_pack", return_value="frozen")
    def test_resume_checks_effective_session_configuration(self, load):
        e = self.engine
        e.agent_session_suite = SimpleNamespace(cfg={"inter_turn_decode_tokens": 144})
        args = self.protocol()
        run._validate_resume(e, args)
        e.agent_session_suite.cfg["inter_turn_decode_tokens"] = 8
        with self.assertRaisesRegex(ValueError, "session workload"):
            run._validate_resume(e, args)

    @patch("redrsi_serve.run.load_pack", return_value="frozen")
    def test_legacy_cold_run_without_sessions_can_resume(self, load):
        args = self.protocol()
        protocol = self.engine.run_dir / "search_protocol.json"
        saved = json.loads(protocol.read_text())
        saved.pop("agent_session_config_digest", None)
        protocol.write_text(json.dumps(saved))
        self.assertEqual(saved, run._validate_resume(self.engine, args))
