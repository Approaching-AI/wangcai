"""CPU-only checks for cold candidate accounting, persistence and agent feedback."""

import json
import tempfile
import unittest
from pathlib import Path

from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard
from redrsi_serve.gui import render_terminal_frame
from redrsi_serve.web_dashboard import _normalize_cluster_payload
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver


def candidate(index):
    return PatchRequest(str(index), "worker", "schedule", "batch", "adjust batch",
                        launch_updates={"max_running_requests": index})


class ColdBoardTests(unittest.TestCase):
    def setUp(self):
        run = tempfile.TemporaryDirectory()
        self.addCleanup(run.cleanup)
        self.run = Path(run.name)
        self.board = self.new_board()
        self.board.set_baseline("base", 100, 100, {}, {}, wave_ms=40)

    def new_board(self):
        return SharedOptimizationBoard(self.run, "model", "test", 1,
                                       cold_only=True, max_consecutive_no_gain=2)

    def resume(self):
        self.board = self.new_board()
        self.assertTrue(self.board.restore_from_existing())
        return self.board.full_dict()

    def test_failure_is_auditable_and_retryable_even_after_resume(self):
        req = candidate(1)
        self.board.record_attempt(req, accepted=False, apply_mode="structural_reload",
                                  reject_reason="launch failed", eval_telemetry={"execution_failure": True})
        self.board.record_attempt(req, accepted=True, apply_mode="structural_reload", after_ms=85, after_tok_s=120,
                                  eval_telemetry={"rollback_error": "restore failed"})
        self.board.record_attempt(req, accepted=False, apply_mode="precheck_reject",
                                  reject_reason="System stopped: budget")
        audit = [json.loads(line)["attempt"] for line in (self.run / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual(len(audit), 3)
        self.assertTrue(all(not row["accepted"] and row["eval_telemetry"]["execution_failure"] for row in audit))
        self.assertIn("restore failed", audit[1]["reject_reason"])
        state = self.resume()
        self.assertEqual(state["execution_failure_count"], 3)
        self.assertEqual(state["accepted_count"], 0)
        self.assertEqual(state["rejected_count"], 0)
        self.assertEqual(state["consecutive_gpu_no_gain"], 0)
        self.assertEqual(state["agents"], [])
        self.assertIsNone(self.board.check_duplicate(req))
        retry = self.board.record_attempt(req, accepted=False, apply_mode="structural_reload", reject_reason="no gain")
        self.assertEqual(retry.seq_id, 4)
        self.assertTrue(self.board.check_duplicate(req))

    def test_only_measured_rejections_advance_convergence(self):
        self.board.record_attempt(candidate(1), accepted=False, apply_mode="structural_reload",
                                  eval_telemetry={"phases_sec": {"accuracy": 0}, "full_ms": 104})
        for i, mode in enumerate(("precheck_reject", "syntax_reject", "unit_test_reject", "compile_reject"), 2):
            self.board.record_attempt(candidate(i), accepted=False, apply_mode=mode)
            self.assertTrue(self.board.check_duplicate(candidate(i)))
        self.board.record_attempt(candidate(6), accepted=False, apply_mode="structural_reload",
                                  eval_telemetry={"execution_failure": True, "phases_sec": {"accuracy": 1}})
        self.assertFalse(self.board.should_stop()[0])
        state = self.resume()
        self.assertEqual(state["rejected_count"], 5)
        self.assertEqual(state["gpu_rejected_count"], 1)
        self.assertEqual(state["agents"][0]["gpu_evals"], 1)
        self.assertEqual(state["agents"][0]["consecutive_rejects"], 1)
        self.assertEqual(state["golden_reached_count"], 2)
        self.assertEqual(state["full_benchmark_count"], 1)
        self.board.record_attempt(candidate(6), accepted=False, apply_mode="structural_reload")
        self.assertEqual(self.board.status, "stopped_converged")

    def test_resume_retains_cumulative_counts_and_accepted_wave(self):
        for i in range(32):
            self.board.record_attempt(candidate(i), accepted=False, apply_mode="precheck_reject")
        self.board.record_attempt(candidate(32), accepted=False, apply_mode="structural_reload",
                                  eval_telemetry={"wave_ms": 20})
        self.assertEqual(self.board.best_wave_ms, 40)
        for i, wave in enumerate((35, 35.1, None), 33):
            self.board.record_attempt(candidate(i), accepted=True, apply_mode="structural_reload",
                                      after_ms=100-i, after_tok_s=100+i, eval_telemetry={"wave_ms": wave})
            self.assertEqual(self.board.best_wave_ms, 35)
        state = self.resume()
        self.assertEqual(state["best_wave_ms"], 35)
        self.assertEqual(state["consecutive_gpu_no_gain"], 0)
        self.assertEqual(len(state["rejected_recent"]), 30)
        self.assertEqual(state["rejected_count"], 33)
        self.board.record_attempt(candidate(36), accepted=False, apply_mode="precheck_reject")
        self.assertEqual(self.resume()["rejected_count"], 34)

    def test_zero_calls_do_not_become_guardrails_or_agent_feedback(self):
        evolution = WorkflowAndFleetEvolver(self.run, cold_only=True)
        outcome = dict(agent_id="worker", role="schedule", target_scope="batch", accepted=False,
                       speedup_pct=0, after_tok_s=None, reject_reason="Hot code swap failed", current_commit="base")
        evolution.record_attempt_outcome(**outcome, eval_telemetry={"execution_failure": True})
        self.assertFalse(evolution.agent_stats)
        tel = {"rebound_call_counts": {"schedule:batch": 0}, "dead_code_warning": "unused"}
        evolution.record_attempt_outcome(**outcome, eval_telemetry=tel)
        self.assertEqual(evolution.agent_stats["worker"]["consecutive_rejects"], 1)
        self.assertFalse(evolution.dead_symbols)
        self.assertFalse(evolution.evolved_guardrails)
        self.assertNotIn("dead_symbols", evolution.summary_dict())
        evolution.dead_symbols["schedule:batch"] = "stale symbol"
        self.assertIsNone(evolution.check_dead_symbol_preflight([FileEdit("schedule.py", "batch")]))
        self.assertFalse(evolution.get_agent_workflow_config("worker", "schedule")["dead_symbols"])
        self.board.record_attempt(candidate(1), accepted=False, apply_mode="structural_reload", eval_telemetry=tel)
        snap = self.board.snapshot_for_agent("global_coordinator")
        self.assertNotIn("hot_resident_launch_keys", snap["your_allowed_acl"])
        self.assertNotIn("cold_restart_launch_keys", snap["your_allowed_acl"])
        self.assertNotIn("rebound_call_counts", snap["rejected_blacklist"][0])
        self.assertNotIn("dead_path_hits", snap["fleet_health_summary"][0])

    def test_terminal_and_web_only_report_observed_startup(self):
        self.assertNotIn("IPC", render_terminal_frame(self.board.full_dict()))
        cache = {"mode": "hit", "ready": True, "startup_sec": 3.2, "generation": 2}
        self.board.record_attempt(candidate(1), accepted=False, apply_mode="structural_reload",
                                  reject_reason="probe failed",
                                  eval_telemetry={"execution_failure": True, "weight_cache": cache})
        state = self.resume()
        for lang, label in (("en", "IPC reuse"), ("zh", "IPC 复用")):
            frame = render_terminal_frame(state, lang)
            self.assertIn(label, frame)
            self.assertIn("probe failed", frame)
        web = _normalize_cluster_payload({}, {"board": state})
        self.assertEqual(web["latest_weight_cache"], {**cache, "seq_id": 1})
        self.assertEqual(web["recent_failures"], [{"seq_id": 1, "reason": "probe failed"}])
        self.assertNotIn("median_hot_eval_s", web)
        self.assertNotIn("dead_symbols_count", web["workflow_evolution"])
        self.board.record_attempt(candidate(2), accepted=False, apply_mode="structural_reload", eval_telemetry={
            "execution_failure": True, "weight_cache": {"mode": "full", "ready": False},
        })
        frame = render_terminal_frame(self.board.full_dict())
        self.assertIn("Startup failed", frame)
        self.assertNotIn("Full load", frame)
        historical = _normalize_cluster_payload({}, {"board": {}})
        self.assertIn("median_hot_eval_s", historical)
        self.assertNotIn("latest_weight_cache", historical)
