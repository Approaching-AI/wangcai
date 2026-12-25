"""Evaluation rules follow what changes on the accepted parent, including after rebase."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from checks import test_cold_runtime as runtime
from checks import test_cold_scheduler as scheduling
from redrsi_serve.board import CudaExtensionSpec, FileEdit, SharedOptimizationBoard
from redrsi_serve.cold_candidate import cold_candidate
from redrsi_serve.launch_preflight import cli_flags, negative_options


class ColdDecisionTests(unittest.TestCase):
    def transaction(self):
        tx = runtime.ColdTransaction()
        self.addCleanup(tx.doCleanups)
        tx.setUp()
        return tx

    def scheduler(self):
        fixture = scheduling.ColdSchedulerTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture

    def test_repeating_launch_and_env_cannot_change_accuracy_wave_or_fingerprint(self):
        tx = self.transaction()
        e = tx.engine
        e.env_overrides = {"EXAMPLE": "1"}
        e._run_golden_accuracy = Mock(return_value=(True, "ok", None, None))
        e._run_matched_wave_screen = Mock(return_value=runtime.sample(51))
        fingerprints = set()
        for updates in ({}, {"launch_updates": {"chunked_prefill_size": 8192}, "env_updates": {"EXAMPLE": "1"}}):
            req = tx.request(edits=[FileEdit("scheduler.py", "x", "1", "2")], **updates)
            fingerprints.add(cold_candidate(e, req).changes.normalized_fingerprint())
            res = tx.evaluate(req)
            self.assertFalse(res["accepted"])
            self.assertIn("MatchedWave", res["reject_reason"])
            self.assertFalse(e._run_golden_accuracy.call_args.kwargs["allow_bf16_ulp"])
        self.assertEqual(len(fingerprints), 1)
        self.assertEqual(tx.launches[0], tx.launches[1])
        self.assertNotIn("full", tx.calls)

    def test_repeated_keys_keep_audit_but_share_real_verdict(self):
        f = self.scheduler()
        f.engine.launch_cfg["tp_size"] = 4
        f.board.current_launch["tp_size"] = 4
        f.board.cli_schema["tp_size"] = {}
        req = f.request()
        req.launch_updates["tp_size"] = 4
        self.assertTrue(f.runner()._validate_candidate_on_cpu(req, {})[0])
        f.engine.apply_verify_and_commit_or_revert.return_value = dict(
            accepted=False, apply_mode="structural_reload", reject_reason="slow")
        first = f.enqueue(req)
        second = f.enqueue(f.request())
        f.dispatch()
        self.assertEqual(first.result().fingerprint, f.request().normalized_fingerprint())
        self.assertIn("Duplicate patch", second.result().reject_reason)
        f.engine.apply_verify_and_commit_or_revert.assert_called_once()
        audit = json.loads((f.board.run_dir / "attempts.jsonl").read_text().splitlines()[0])
        self.assertEqual(audit["request"]["launch_updates"]["tp_size"], 4)

    def test_noop_is_audit_only_even_after_resume(self):
        f = self.scheduler()
        req = f.request()
        req.launch_updates = {"chunked_prefill_size": 8192}
        f.engine.is_effective_noop = lambda r: cold_candidate(f.engine, r).is_noop()
        first = f.enqueue(req)
        f.dispatch()
        self.assertIn("No effective runtime change", first.result().reject_reason)
        restored = SharedOptimizationBoard(f.board.run_dir, "test", "cpu", 1, cold_only=True)
        self.assertTrue(restored.restore_from_existing())
        self.assertIsNone(restored.check_duplicate(req))
        self.assertEqual(restored.full_dict()["rejected_count"], 0)
        change = f.request(0)
        rec = restored.record_attempt(change, accepted=True, apply_mode="structural_reload",
                                      after_ms=90, after_tok_s=1100, git_commit="next",
                                      updated_launch=change.launch_updates)
        self.assertGreater(rec.seq_id, first.result().seq_id)
        f.engine.launch_cfg = restored.current_launch
        f.board = f.scheduler.board = restored
        f.engine.apply_verify_and_commit_or_revert.return_value = dict(accepted=False, apply_mode="structural_reload")
        second = f.enqueue(req)
        f.dispatch()
        self.assertEqual(second.result().apply_mode, "structural_reload")
        f.engine.apply_verify_and_commit_or_revert.assert_called_once()

    def test_init_only_fence_uses_real_edits(self):
        f = self.scheduler()
        rel = "sglang/srt/models/test_model.py"
        source = f.root / rel
        source.parent.mkdir(parents=True)
        source.write_text("class Linear:\n    def __init__(self):\n        self.scale = 0\n"
                          "    def forward(self, x):\n        return x + 0\n")
        req = f.request()
        req.role = "model_layer"
        req.launch_updates.clear()
        req.edits = [FileEdit(rel, "Linear", "self.scale = 0", "self.scale = 1")]
        runner = f.runner(req.role)
        self.assertIn("__init__", runner._validate_candidate_on_cpu(req, {})[1])
        req.launch_updates = {"attention_backend": None}
        self.assertIn("__init__", runner._validate_candidate_on_cpu(req, {})[1])
        self.assertIn("__init__", f.enqueue(req).result(timeout=1).reject_reason)
        req.launch_updates = {"attention_backend": "triton"}
        self.assertTrue(runner._validate_candidate_on_cpu(req, {})[0])
        req.launch_updates.clear()
        req.edits.append(FileEdit(rel, "Linear.forward", "return x + 0", "return x"))
        self.assertTrue(runner._validate_candidate_on_cpu(req, {})[0])

    @patch.dict(os.environ, {"ORSI_FORBIDDEN_LAUNCH_KEYS": "max_prefill_tokens"})
    def test_implicit_frozen_cap_blocked_before_stop(self):
        tx = self.transaction()
        req = tx.request(launch_updates={"chunked_prefill_size": 16384})
        self.assertIn("frozen", tx.evaluate(req)["reject_reason"])
        self.assertEqual(tx.calls, [])
        self.assertFalse((tx.engine.engine_dir / "orsi_accepted_launch.json").exists())
        f = self.scheduler()
        self.assertIn("frozen", f.runner()._validate_candidate_on_cpu(req, {})[1])
        self.assertIn("frozen", f.enqueue(req).result(timeout=1).reject_reason)
        req.launch_updates["max_prefill_tokens"] = 8192
        self.assertTrue(f.runner()._validate_candidate_on_cpu(req, {})[0])
        self.assertTrue(tx.evaluate(req)["accepted"])
        self.assertEqual(tx.launches[-1]["max_prefill_tokens"], 8192)

    @patch.dict(os.environ, {"ORSI_FORBIDDEN_LAUNCH_KEYS": "cuda_graph_max_bs_decode"})
    def test_graph_json_cannot_bypass_frozen_flat_key(self):
        tx = self.transaction()
        tx.engine.launch_cfg = {"cuda_graph_config": {"decode": {"max_bs": 32, "bs": [1, 32]}}}
        req = tx.request(launch_updates={"max_running_requests": 64})
        self.assertIn("cuda_graph_max_bs_decode", tx.evaluate(req)["reject_reason"])
        self.assertEqual(tx.calls, [])

    def test_conflicting_readback_stops_before_golden(self):
        tx = self.transaction()
        e = tx.engine
        original = dict(e.launch_cfg)
        for supplied, observed in (
            ({"chunked_prefill_size": 4096}, original),
            ({"cuda_graph_max_bs_decode": 64}, {"cuda_graph_config": {"decode": {"max_bs": 32}}}),
        ):
            e.candidate_runtime_launch = {"single": observed}
            res = tx.evaluate(tx.request(launch_updates=supplied))
            self.assertEqual(res["apply_mode"], "startup_reject")
            self.assertIn("mismatch", res["reject_reason"])
            self.assertEqual(e.launch_cfg, original)
            self.assertNotIn("golden", tx.calls)

    def test_invalid_phase_cannot_hide_behind_effective_edit(self):
        f = self.scheduler()
        f.engine.decode_host = "decode"
        req = f.request()
        req.decode_launch_updates = {"chunked_prefill_size": 1024}
        self.assertIn("ignored", f.runner()._validate_candidate_on_cpu(req, {})[1])
        self.assertIn("ignored", f.enqueue(req).result(timeout=1).reject_reason)
        f.engine.apply_verify_and_commit_or_revert.assert_not_called()

    def test_negative_boolean_cli_uses_native_pair(self):
        e = self.transaction().engine
        e._cli_schema_cache = {"dllm_fdfo": {}, "no_dllm_fdfo": {}, "other": {}}
        launch = {"dllm_fdfo": False, "other": False, "_internal": True}
        self.assertEqual(e._launch_flags(launch), ["--no-dllm-fdfo"])
        self.assertEqual(e._launch_flags(launch), cli_flags(launch, negative_options(e._cli_schema_cache)))

    def test_different_compiled_kernels_do_not_share_a_verdict(self):
        tx = self.transaction()
        def key(name, flag):
            ext = CudaExtensionSpec(name, "kernel", extra_cuda_cflags=[flag])
            return tx.request(cuda_extension=ext).normalized_fingerprint()

        self.assertNotEqual(key("op1", "-DA=1"), key("op1", "-DA=2"))
        self.assertNotEqual(key("op1", "-DA=1"), key("op2", "-DA=1"))

    def test_rebase_rechecks_tp_memory_guard(self):
        f = self.scheduler()
        f.board.cli_schema.update(tp_size={}, mem_fraction_static={})
        f.board.current_launch["tp_size"] = f.engine.launch_cfg["tp_size"] = 4
        req = f.request()
        req.role = "global_coordinator"
        req.launch_updates = {"tp_size": 4, "mem_fraction_static": 0.6}
        queued = f.enqueue(req)
        f.board.current_commit = "new"
        f.engine.launch_cfg["tp_size"] = 8
        f.dispatch()
        self.assertIn("TP reduced", queued.result().reject_reason)
        self.assertIsNone(f.board.check_duplicate(req))
        f.engine.apply_verify_and_commit_or_revert.assert_not_called()
