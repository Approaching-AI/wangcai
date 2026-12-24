"""CPU-only regression checks for cold scheduling, role scope and feedback."""

import json
import pathlib
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard
from redrsi_serve.governance.sandbox import COLD_MANAGED_LAUNCH_KEYS, verify_role_write_acl_and_hygiene
from redrsi_serve.launch_preflight import NativeLaunchPreflight
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler, _QueuedItem
from redrsi_serve.orchestration.workflow_helpers import launch_implementation_from_investigation


class ColdSchedulerTests(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.board = SharedOptimizationBoard(self.root / "run", "test", "cpu", 1, cold_only=True)
        launch = {"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}
        self.board.set_baseline("base", 100, 1000, launch, {})
        self.board.cli_schema = {key: {} for key in (*launch, "attention_backend", *COLD_MANAGED_LAUNCH_KEYS)}
        self.engine = SimpleNamespace(
            cold_only=True, engine_dir=self.root, engine_kind="sglang", model_path=self.root,
            decode_host="",
            launch_cfg=launch, env_overrides={}, speed_requests=1, speed_input_len=1, speed_output_len=1,
            gpu_count=1, gpu_name="cpu", baseline_startup_sec=180, _hook_supported=True,
            _vllm_control_enabled=True, requires_structural_reload=Mock(side_effect=AssertionError),
            apply_verify_and_commit_or_revert=Mock(), collect_fast_profile=Mock(return_value=[]),
        )
        self.scheduler = CentralGPUScheduler(self.engine, self.board)
        self.addCleanup(self.scheduler.stop, wait=True)
        self.scheduler._native_preflight.check = Mock(return_value={"status": "valid"})

    def runner(self, role="schedule"):
        return ParallelNestedWorkflowRunner(
            agent_id="agent", role=role, mission="test", llm=Mock(), scheduler=self.scheduler,
            board=self.board, engine_dir=self.root, repo_root=pathlib.Path(__file__).resolve().parents[1],
            task_notes=ThreadSafeTaskNotes(self.board.run_dir),
        )

    def request(self, n=1):
        return PatchRequest(str(n), "agent", "schedule", "launch::chunked_prefill_size", "test",
                            launch_updates={"chunked_prefill_size": 4096 + n}, declared_eval_tier="hot_graph")

    def enqueue(self, req):
        future = Future()
        self.scheduler._validate_on_cpu_and_enqueue(req, future)
        return future

    def dispatch(self):
        # Drain synchronously so queue order and state assertions do not depend on sleeps.
        with patch.object(self.board, "should_stop", side_effect=lambda: (self.scheduler._ready_q.empty(), "")):
            self.scheduler._gpu_consumer_loop()

    def test_investigation_and_cpu_checks_use_accepted_commit_during_another_trial(self):
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

        rel = "sglang/srt/layers/attention/op.py"
        source = self.root / rel
        source.parent.mkdir(parents=True)
        source.write_text("def forward(x):\n    return x + 0  # accepted source\n")
        config = self.root / "orsi_accepted_stage_overrides.json"
        config.write_text(json.dumps({"env": {"TEST_VARIANT": "accepted"}}))
        git("init", "-q")
        git("add", rel, config.name)
        git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        commit = git("rev-parse", "--short", "HEAD")
        self.board.set_baseline(commit, 100, 1000, self.board.current_launch, {})

        # Candidate A is still running. Neither the checkout nor env_overrides is an accepted view.
        source.write_text("def forward(x):\n    return x + 9  # temporary source\n")
        self.engine.env_overrides = {"TEST_VARIANT": "temporary"}
        self.engine.python_bin = sys.executable
        self.engine.accelerator_profile = {}
        runner = self.runner("kernel_attn")
        runner.explicit_files = [rel]
        stop = threading.Event()
        with patch("redrsi_serve.nested_workflow.build_target_digest", return_value={}) as digest, \
                patch("redrsi_serve.nested_workflow.NativeReActInvestigator.investigate",
                      side_effect=lambda **kwargs: stop.set()) as investigate:
            runner.run_one_workflow_round(stop)
        context = investigate.call_args.kwargs["context"]
        self.assertEqual(context["current_env"], {"TEST_VARIANT": "accepted"})
        self.assertIn("accepted source", context["premounted_hot_source_windows"][rel])
        snapshot = investigate.call_args.kwargs["toolbox"].engine_dir
        self.assertEqual(snapshot, digest.call_args.kwargs["engine_dir"])
        self.assertNotEqual(snapshot, self.root)

        other = PatchRequest("B", "agent", "kernel_attn", rel, "test",
                             edits=[FileEdit(rel, "forward", "return x + 0", "return x")])
        self.assertTrue(runner._validate_candidate_on_cpu(other, {})[0])
        self.assertFalse(self.enqueue(other).done())
        self.assertIsNone(self.board.check_duplicate(other))
        self.assertIn("temporary source", source.read_text())
        self.assertEqual(self.engine.env_overrides["TEST_VARIANT"], "temporary")

        def validate(argv, **kwargs):
            self.assertEqual(kwargs["cwd"], snapshot)
            self.assertEqual(kwargs["env"]["TEST_VARIANT"], "accepted")
            pathlib.Path(argv[-1]).write_text(json.dumps({"status": "valid"}))

        with patch("redrsi_serve.launch_preflight.subprocess.run", side_effect=validate):
            result = NativeLaunchPreflight.check(self.scheduler._native_preflight, self.request())
        self.assertEqual(result["status"], "valid")

    def test_noop_checked_only_after_previous_transaction(self):
        req = self.request()
        self.engine.launch_cfg = {**self.board.current_launch, **req.launch_updates, "schedule_policy": "fcfs"}
        self.engine.is_effective_noop = Mock(side_effect=lambda r: all(
            self.engine.launch_cfg[k] == v for k, v in r.launch_updates.items()))
        queued = self.enqueue(req)
        self.assertFalse(queued.done())
        self.engine.is_effective_noop.assert_not_called()
        self.engine.launch_cfg = dict(self.board.current_launch)
        self.engine.apply_verify_and_commit_or_revert.return_value = dict(accepted=False, apply_mode="structural_reload")
        self.dispatch()
        self.assertEqual(queued.result().apply_mode, "structural_reload")
        self.engine.is_effective_noop.assert_called_once_with(req)

    def test_direct_rebase_preserves_original_schema_restrictions(self):
        self.scheduler.team_mgr_ref = SimpleNamespace(agent_mode="direct")
        req = self.request()
        req.role = "global_coordinator"
        req.launch_updates = {"unknown_flag": True}
        queued = self.enqueue(req)
        self.assertFalse(queued.done())
        self.dispatch()
        self.assertIn("Rebase check: CLI flag", queued.result().reject_reason)
        self.engine.apply_verify_and_commit_or_revert.assert_not_called()

    def test_resume_and_respawn_allocate_new_round_directories(self):
        rounds = self.board.run_dir / "nested_workflows" / "agent"
        existing = rounds / "round_004"
        existing.mkdir(parents=True)
        previous = existing / "implement_output.json"
        previous.write_text("preserved")
        first, second = self.runner(), self.runner()
        stop = threading.Event()
        stop.set()
        with patch("redrsi_serve.nested_workflow.build_target_digest", return_value={}):
            first.run_one_workflow_round(stop)
            second.run_one_workflow_round(stop)
        self.assertEqual(previous.read_text(), "preserved")
        self.assertTrue((rounds / "round_005").is_dir())
        self.assertTrue((rounds / "round_006").is_dir())

    def test_launch_shortcut_keeps_explicit_coupling_and_ignores_old_tier(self):
        updates = {"chunked_prefill_size": 16384, "max_prefill_tokens": 8192}
        proposal = {"eval_mode": "hot_fast", "launch_overrides": updates}
        decision = {"action": "propose_candidate", "summary": "test", "implementation": proposal}
        acl = self.board.snapshot_for_agent("schedule")["your_allowed_acl"]
        shortcut = launch_implementation_from_investigation(decision, acl, cold_only=True)
        self.assertEqual(shortcut["eval_mode"], "cold_restart")
        runner = self.runner()
        for candidate in (proposal, shortcut):
            req, _ = runner._parse_proposal_to_patch_request(candidate)
            self.assertEqual(req.launch_updates, updates)
            self.assertEqual(req.resolved_eval_tier, "cold_restart")
            self.assertIsNone(req.recapture_decode_graph)
            self.assertTrue(runner._validate_candidate_on_cpu(req, {})[0])

    def test_specialists_keep_source_scope_without_hot_quotas_or_symbol_bans(self):
        for role, path in (("kernel_attn", "layers/attention/op.py"), ("comm_compile", "distributed/op.py"),
                           ("spec_graph", "speculative/op.py")):
            rel = "sglang/srt/" + path
            source = self.root / rel
            source.parent.mkdir(parents=True)
            source.write_text("def forward(x):\n    return x + 0\n")
            req = PatchRequest(role, "agent", role, rel, "test", declared_eval_tier="hot_fast",
                               edits=[FileEdit(rel, "forward", "return x + 0", "return x")])
            runner = self.runner(role)
            runner.evolver = Mock()
            self.assertTrue(runner._validate_candidate_on_cpu(req, {})[0])
            runner.evolver.check_dead_symbol_preflight.assert_not_called()
            self.assertFalse(self.enqueue(req).done())
            req_out = PatchRequest("out", "agent", "kernel_norm", rel, "wrong role", edits=req.edits)
            self.assertFalse(verify_role_write_acl_and_hygiene(req_out, self.root, cold_only=True)[0])
        self.assertEqual(self.scheduler._native_preflight.check.call_count, 3)
        self.assertEqual([x.priority for x in self.scheduler._ready_q.queue], [2, 2, 2])
        init = self.request()
        init.launch_updates.clear()
        init.edits = [FileEdit(rel, "Model.__init__", "before", "after")]
        ok, reason, _ = verify_role_write_acl_and_hygiene(init, self.root, cold_only=True, cold_only_runtime=True)
        self.assertFalse(ok)
        self.assertIn("__init__", reason)

    def test_controller_settings_and_invalid_stage_values_never_reach_gpu(self):
        self.engine.decode_host = "decode"
        acl = self.board.snapshot_for_agent("global_coordinator")["your_allowed_acl"]
        self.assertFalse(COLD_MANAGED_LAUNCH_KEYS.intersection(acl["allowed_launch_keys"]))
        for key in COLD_MANAGED_LAUNCH_KEYS:
            req = self.request()
            req.role = "global_coordinator"
            req.decode_launch_updates = {key: "test"}
            self.assertEqual(self.enqueue(req).result(timeout=1).apply_mode, "precheck_reject")
        for key in ("OPEN_RSI_COLD_ONLY", "SGLANG_WEIGHT_CACHE_SOCKET"):
            req = self.request()
            req.env_updates = {key: "0"}
            self.assertEqual(self.enqueue(req).result(timeout=1).apply_mode, "precheck_reject")
        req = self.request()
        self.board.cli_schema["chunked_prefill_size"]["choices"] = ["4096"]
        req.prefill_launch_updates = {"chunked_prefill_size": 4096}
        self.assertIn("Invalid enum", self.enqueue(req).result(timeout=1).reject_reason)
        self.scheduler._native_preflight.check.assert_not_called()

    def test_stage_support_checked_in_nested_direct_and_rebase(self):
        req = self.request()
        req.prefill_launch_updates = {"max_prefill_tokens": 4096}
        runner = self.runner()
        self.assertIn("split prefill/decode", runner._validate_candidate_on_cpu(req, {})[1])
        self.scheduler.team_mgr_ref = SimpleNamespace(agent_mode="direct")
        rejected = self.scheduler.submit(req).result(timeout=2)
        self.assertIn("split prefill/decode", rejected.reject_reason)

        self.engine.decode_host = "decode"
        split_req = self.request(2)
        split_req.prefill_launch_updates = {"max_prefill_tokens": 8192}
        self.assertTrue(runner._validate_candidate_on_cpu(split_req, {})[0])
        future = self.enqueue(split_req)
        self.assertFalse(future.done())
        self.engine.decode_host = ""
        self.dispatch()
        self.assertIn("Rebase check: Stage overrides", future.result().reject_reason)
        self.engine.apply_verify_and_commit_or_revert.assert_not_called()

    @patch("redrsi_serve.orchestration.scheduler.time.monotonic", return_value=159)
    def test_fifo_and_aging_against_diagnostic_probes(self, clock):
        scheduler = self.scheduler
        scheduler._hot_evals_since_cold = 0
        first = _QueuedItem(2, 1, self.request(1), Future(), queued_at=100)
        second = _QueuedItem(2, 2, self.request(2), Future(), queued_at=110)
        probe = _QueuedItem(0, 3, self.request(3), Future(), queued_at=150, kind="operator_probe")
        for item in (second, first, probe):
            scheduler._ready_q.put(item)
        self.assertIs(scheduler._next_ready_item(), probe)
        scheduler._ready_q.put(probe)
        clock.return_value = 160
        self.assertIs(scheduler._next_ready_item(), first)
        self.assertIs(scheduler._next_ready_item(), probe)
        self.assertIs(scheduler._next_ready_item(), second)

    @patch("redrsi_serve.orchestration.scheduler.compute_roofline_bounds", return_value={})
    def test_profile_before_next_restart_and_queued_noop(self, _roofline):
        first, second = self.enqueue(self.request()), self.enqueue(self.request(2))
        self.engine.is_effective_noop = Mock(side_effect=[False, True])
        self.engine.apply_verify_and_commit_or_revert.return_value = dict(
            accepted=True, after_ms=90, after_tok_s=1111, apply_mode="structural_reload", git_commit="next",
        )
        self.scheduler._last_profile_finished = float("inf")
        with patch("redrsi_serve.deliverable.export_out_of_the_box_deliverable"):
            self.dispatch()
        self.assertTrue(first.result().accepted)
        self.assertIn("queued rebase", second.result().reject_reason)
        self.engine.requires_structural_reload.assert_not_called()
        self.engine.collect_fast_profile.assert_called_once()
        self.engine.apply_verify_and_commit_or_revert.assert_called_once()

    def test_rollback_error_halts_dispatch_and_is_audit_only(self):
        first, second = self.enqueue(self.request()), self.enqueue(self.request(2))
        self.scheduler.evolver = Mock()
        self.scheduler.team_mgr_ref = SimpleNamespace(agent_mode="parallel")
        self.engine.apply_verify_and_commit_or_revert.return_value = dict(
            accepted=False, apply_mode="runtime_error", eval_telemetry={"rollback_error": "restore failed"},
        )
        self.dispatch()
        self.assertTrue(first.result().eval_telemetry["execution_failure"])
        self.assertTrue(second.cancelled())
        self.assertEqual(self.board.status, "stopped_error")
        self.assertEqual(self.board.full_dict()["execution_failure_count"], 1)
        self.assertIsNone(self.board.check_duplicate(self.request()))
        self.assertFalse(self.scheduler.evolver.mock_calls)
        self.engine.apply_verify_and_commit_or_revert.assert_called_once()

    def test_failure_can_retry_and_only_measured_rejection_teaches(self):
        runner = self.runner()
        runner.skills_kb = Mock()
        runner.skills_kb.build_role_context.return_value = ("", [], 0)
        runner.llm.chat_json_with_stats.return_value = (
            {"action": "propose_candidate", "summary": "test",
             "implementation": {"launch_overrides": self.request().launch_updates}}, .1, 10,
        )
        self.engine.apply_verify_and_commit_or_revert.side_effect = [
            RuntimeError("worker unavailable"),
            dict(accepted=False, apply_mode="structural_reload", reject_reason="FastProbe request timed out",
                 eval_telemetry={"phases_sec": {"accuracy": 1.0}}),
        ]
        self.scheduler.start()
        with patch.object(runner, "_get_or_refresh_digest", return_value={}):
            runner.run_one_workflow_round(threading.Event())
            self.assertIn("No performance verdict", runner.last_feedback)
            self.assertEqual(runner.consecutive_gpu_non_adopt, 0)
            runner.skills_kb.record_negative_experience.assert_not_called()
            self.assertIsNone(self.board.check_duplicate(self.request()))
            runner.run_one_workflow_round(threading.Event())
        self.scheduler.stop(wait=True)
        runner.skills_kb.record_negative_experience.assert_called_once()
        self.assertEqual(runner.consecutive_gpu_non_adopt, 1)
        self.assertEqual(self.board.full_dict()["gpu_rejected_count"], 1)
        notes = runner.task_notes.render_markdown()
        self.assertIn("FastProbe", notes)
        self.assertNotIn("worker unavailable", notes)
        self.assertNotIn("call_counts", notes)
        for call in runner.llm.chat_json_with_stats.call_args_list:
            prompt = "".join(call.args[:2])
            for obsolete in ("hot_fast", "hot_graph", "hot_resident_launch_keys", "banned_dead_symbols"):
                self.assertNotIn(obsolete, prompt)
        self.scheduler._append_evolution_telemetry_row()
        row = json.loads((self.board.run_dir / "evolution_telemetry.jsonl").read_text().splitlines()[-1])
        self.assertEqual(row["execution_failure_count"], 1)
        self.assertEqual(row["total_gpu_trials"], 1)
        self.assertNotIn("tier_counts", row)

    def test_claim_loss_cancels_only_queued_work(self):
        runner = self.runner()
        for running in (True, False):
            future = Mock()
            future.result.side_effect = [TimeoutError(), "actual verdict"]
            future.done.return_value = False
            future.cancel.return_value = not running
            with patch("redrsi_serve.nested_workflow.time.monotonic", side_effect=[0, 61, 61]), \
                    patch.object(self.board, "try_claim", return_value=False) as claim:
                result = runner._await_evaluation(self.request(), future, threading.Event())
            claim.assert_called_once()
            self.assertEqual(result, "actual verdict" if running else None)
