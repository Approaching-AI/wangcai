"""Regression coverage for the cold SGLang graph and shared weight boundaries."""

import argparse
import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from redrsi_serve.board import PatchRequest
from redrsi_serve.cold_runtime import effective_updates, graph_changed_keys, graph_mismatch, merge_launch
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.runtime.hardware import stage_launch
from redrsi_serve.runtime.weight_cache import bypass_reason


class ColdGraph(unittest.TestCase):
    def setUp(self):
        e = self.engine = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.cold_only, e.engine_kind, e.decode_host = True, "sglang", ""
        e._cli_schema_cache = {key: {} for key in (
            "cuda_graph_config", "disable_cuda_graph",
            "cuda_graph_max_bs_decode", "cuda_graph_bs_decode", "cuda_graph_backend_decode",
            "cuda_graph_max_bs_prefill", "cuda_graph_bs_prefill", "cuda_graph_backend_prefill",
            "cuda_graph_prefill_max_context", "cuda_graph_max_seq_len_prefill",
            "disable_decode_cuda_graph", "disable_prefill_cuda_graph")}
        e.launch_cfg, e.accepted_runtime_launch, e.env_overrides = {}, {}, {}

    @staticmethod
    def request(updates, **kwargs):
        return PatchRequest("p", "agent", "spec_graph", "scope", "test", launch_updates=updates, **kwargs)

    def propose(self, **updates):
        e = self.engine
        req = self.request(updates)
        before = copy.deepcopy((req, e.launch_cfg, e.accepted_runtime_launch))
        proposal = effective_updates(e, req)
        self.assertEqual((req, e.launch_cfg, e.accepted_runtime_launch), before)
        return merge_launch(e.launch_cfg, proposal.launch_updates)

    def test_implicit_nested_limits_and_same_value_noop(self):
        self.engine.accepted_runtime_launch = {"single": {
            "max_running_requests": 48, "chunked_prefill_size": 8192, "max_prefill_tokens": 4096,
            "cuda_graph_max_bs_decode": None, "cuda_graph_bs_decode": None,
            "cuda_graph_config": {"decode": {"max_bs": 32, "bs": [1, 3, 32], "backend": "full"},
                                  "prefill": {"backend": "breakable"}}}}
        self.assertEqual(self.propose(max_running_requests=64), {
            "max_running_requests": 64, "cuda_graph_max_bs_decode": 64,
            "cuda_graph_bs_decode": [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]})
        for updates in ({"cuda_graph_max_bs_decode": 32}, {"cuda_graph_bs": [1, 3, 32]},
                        {"max_running_requests": 48}, {"chunked_prefill_size": 8192},
                        {"cuda_graph_config": {"decode": {"max_bs": 32}}},
                        {"disable_decode_cuda_graph": False}, {"cuda_graph_backend_prefill": "breakable"}):
            with self.subTest(updates=updates):
                self.assertTrue(self.engine.is_effective_noop(self.request(updates)))
        self.assertNotIn("cuda_graph_bs_decode", self.propose(cuda_graph_max_bs_decode=32, schedule_policy="fcfs"))
        self.assertEqual(self.propose(chunked_prefill_size=16384)["max_prefill_tokens"], 16384)

    def test_legacy_aliases_and_explicit_limits(self):
        e = self.engine
        e.launch_cfg = {"cuda_graph_max_bs_decode": 32, "cuda_graph_bs_decode": [1, 3, 32]}
        self.assertEqual(self.propose(cuda_graph_max_bs=32), e.launch_cfg)
        self.assertEqual(self.propose(cuda_graph_bs=[3, 6], cuda_graph_max_bs_decode=10),
                         {"cuda_graph_max_bs_decode": 6, "cuda_graph_bs_decode": [3, 6]})
        e._cli_schema_cache = {"cuda_graph_max_bs": {}, "cuda_graph_bs": {}}
        e.launch_cfg = {"cuda_graph_max_bs": 32, "cuda_graph_bs": [1, 3, 32]}
        self.assertEqual(self.propose(cuda_graph_max_bs=6),
                         {"cuda_graph_max_bs": 6, "cuda_graph_bs": [1, 2, 4, 6]})

    def test_json_and_flat_update_precedence(self):
        e = self.engine
        e.launch_cfg = {"cuda_graph_config": json.dumps({
            "decode": {"backend": "disabled", "max_bs": 32, "bs": [1, 3, 32]},
            "prefill": {"backend": "full", "full_prefill_max_req": 32, "max_context_size": 8192}})}
        result = self.propose(cuda_graph_max_bs_decode=16, cuda_graph_backend_decode="full")
        graph = result["cuda_graph_config"]
        self.assertEqual(graph["decode"], {"backend": "full", "max_bs": 16, "bs": [1, 2, 4, 8, 16]})
        self.assertEqual(graph["prefill"], json.loads(e.launch_cfg["cuda_graph_config"])["prefill"])
        result = self.propose(disable_cuda_graph=True, cuda_graph_backend_decode="disabled",
                              cuda_graph_config={"decode": {"backend": "full"}, "prefill": {"max_context_size": 4096}})
        self.assertEqual(result["cuda_graph_config"]["decode"]["backend"], "full")
        self.assertEqual(result["cuda_graph_config"]["decode"]["bs"], [1, 3, 32])
        self.assertEqual(result["cuda_graph_config"]["prefill"],
                         {"backend": "disabled", "full_prefill_max_req": 32, "max_context_size": 4096})

    def test_backend_switches_override_inherited_flags(self):
        e = self.engine
        e.launch_cfg = {"cuda_graph_backend_decode": "full"}
        self.assertEqual(self.propose(disable_decode_cuda_graph=True)["cuda_graph_backend_decode"], "disabled")
        e.launch_cfg = {"disable_cuda_graph": True}
        for updates in ({"disable_decode_cuda_graph": False}, {"disable_cuda_graph": False},
                        {"cuda_graph_backend_decode": "full"}):
            result = self.propose(**updates)
            self.assertFalse(result.get("disable_cuda_graph"))
            self.assertEqual(result["cuda_graph_backend_decode"], "full")
            self.assertTrue(result["disable_prefill_cuda_graph"])
        result = self.propose(disable_prefill_cuda_graph=False)
        self.assertEqual(result["cuda_graph_backend_prefill"], "breakable")
        self.assertTrue(result["disable_decode_cuda_graph"])

    def test_stage_specific_graph_preserved(self):
        e = self.engine
        e.decode_host = "other"
        e.launch_cfg = {"disaggregation_mode": "dp_pool"}
        e.prefill_overrides = {"cuda_graph_config": {"decode": {"max_bs": 64, "bs": [1, 3, 64]}}}
        e.decode_overrides = {"cuda_graph_config": {"decode": {"max_bs": 32, "bs": [1, 32]}}}
        req = self.request({"cuda_graph_max_bs_decode": 64, "cuda_graph_backend_decode": "full"},
                           decode_launch_updates={"disable_decode_cuda_graph": True})
        actual = effective_updates(e, req)
        base = merge_launch(e.launch_cfg, actual.launch_updates)
        prefill = stage_launch(base, merge_launch(e.prefill_overrides, actual.prefill_launch_updates), "prefill")
        decode = stage_launch(base, merge_launch(e.decode_overrides, actual.decode_launch_updates), "decode")
        self.assertEqual(prefill["cuda_graph_config"]["decode"]["bs"], [1, 3, 64])
        self.assertEqual(prefill["cuda_graph_backend_decode"], "full")
        self.assertEqual(decode["cuda_graph_config"]["decode"]["max_bs"], 64)
        self.assertEqual(decode["cuda_graph_config"]["decode"]["bs"][-1], 64)
        self.assertEqual(decode["cuda_graph_backend_decode"], "disabled")
        self.assertNotIn("disable_decode_cuda_graph", decode)

    def test_stage_false_switch_supersedes_global_true(self):
        e = self.engine
        e.decode_host = "other"
        e.launch_cfg = {"disaggregation_mode": "dp_pool"}
        e.prefill_overrides, e.decode_overrides = {}, {}
        req = self.request({"disable_cuda_graph": True}, decode_launch_updates={"disable_cuda_graph": False})
        actual = effective_updates(e, req)
        self.assertEqual(actual.launch_updates, {})
        self.assertEqual(actual.prefill_launch_updates, {"disable_cuda_graph": True})
        self.assertEqual(actual.decode_launch_updates, {})

    def test_mismatch_only_known_fields_and_native_precedence(self):
        observed = {"cuda_graph_backend_decode": "disabled", "cuda_graph_max_bs_decode": None,
                    "cuda_graph_config": {"decode": {"max_bs": 32, "backend": "full"}}}
        self.assertIn("decode.max_bs", graph_mismatch({"cuda_graph_max_bs": 64}, observed))
        self.assertIn("decode.backend", graph_mismatch({"disable_decode_cuda_graph": True}, observed))
        self.assertEqual(graph_mismatch({"cuda_graph_backend_decode": "full"}, observed), "")
        self.assertEqual(graph_mismatch({"cuda_graph_bs": [10, 20]}, observed), "")
        self.assertEqual(graph_mismatch({"cuda_graph_config": {"prefill": {"backend": "full"}}}, observed), "")
        self.assertEqual(graph_mismatch({"disable_cuda_graph": True}, {"disable_cuda_graph": False}), "")
        self.assertEqual(graph_mismatch({"cuda_graph_max_bs": 64}, None), "")

    def test_frozen_keys_include_only_changed_fields_and_their_aliases(self):
        prior = {"cuda_graph_config": {"decode": {"backend": "full", "max_bs": 32},
                                       "prefill": {"backend": "breakable"}}}
        self.engine.launch_cfg = prior
        result = self.propose(max_running_requests=64)
        self.assertEqual(graph_changed_keys(prior, result), {
            "cuda_graph_max_bs", "cuda_graph_max_bs_decode", "cuda_graph_bs", "cuda_graph_bs_decode"})
        result = self.propose(cuda_graph_config={"prefill": {"max_seq_len": 1024}})
        self.assertEqual(graph_changed_keys(prior, result), {"cuda_graph_max_seq_len_prefill"})
        result = self.propose(cuda_graph_backend_prefill="full")
        self.assertEqual(graph_changed_keys(prior, result), {"cuda_graph_backend_prefill"})
        result = self.propose(disable_decode_cuda_graph=True)
        self.assertEqual(graph_changed_keys(prior, result), {"cuda_graph_backend_decode", "disable_decode_cuda_graph"})
        self.assertEqual(graph_changed_keys({"cuda_graph_bs": [1, 32]}, {"cuda_graph_bs_decode": [1, 32]}), set())
        self.assertEqual(graph_changed_keys({"cuda_graph_bs": [1, 32]}, {"cuda_graph_bs_decode": [1, 3, 32]}),
                         {"cuda_graph_bs", "cuda_graph_bs_decode"})

    def test_dflash_never_shares_target(self):
        for algorithm in ("DFLASH", "dflash", " DFlash "):
            launch = {"speculative_algorithm": algorithm}
            self.assertIn("DFLASH", bypass_reason(SimpleNamespace(), launch))
            self.assertEqual(launch, {"speculative_algorithm": algorithm})

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "requires SGLang's native argument resolver")
    def test_native_cold_cli_matches_historical_worker(self):
        from sglang.srt import runtime_context
        from sglang.srt.arg_groups import cuda_graph_hook as hook
        from sglang.srt.server_args import ServerArgs
        from redrsi_serve.sglang_hot_hook import _mutate_live_cuda_graph_config_in_place

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        def resolve(launch):
            flags = self.engine._launch_flags(launch)
            args = parser.parse_args(["--model-path", "parser-only", *flags])
            resolved = {}
            with patch.object(hook, "resolving_view", lambda a: a), \
                    patch.object(hook, "declare_resolution", lambda *a, **kw: resolved.update(kw)):
                hook.parse_cuda_graph_config(args)
            return resolved["cuda_graph_config"]

        for base, changes in (
            ({"cuda_graph_backend_decode": "full"}, {"disable_decode_cuda_graph": True}),
            ({"disable_cuda_graph": True}, {"disable_decode_cuda_graph": False}),
            ({"disable_cuda_graph": True}, {"disable_prefill_cuda_graph": False}),
            ({"disable_cuda_graph": True}, {"disable_cuda_graph": False}),
            ({"cuda_graph_config": {"decode": {"max_bs": 32, "bs": [1, 3, 32]}}},
             {"cuda_graph_max_bs_decode": 64}),
            ({"cuda_graph_config": {"decode": {"backend": "disabled"}}},
             {"cuda_graph_backend_decode": "full"}),
            ({"cuda_graph_config": {"prefill": {"max_seq_len": 32, "max_bs": 128}}},
             {"cuda_graph_max_seq_len_prefill": 1024}),
            ({"cuda_graph_max_bs_decode": 32}, {"max_running_requests": 64}),
        ):
            with self.subTest(base=base, changes=changes):
                self.engine.launch_cfg = base
                previous = resolve(base)
                live = {}
                ctx = SimpleNamespace(override=lambda **kw: live.update(kw))
                runtime = SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=previous))
                with patch.object(runtime_context, "get_context", lambda: ctx), \
                        patch.object(runtime_context, "get_exec", lambda: runtime):
                    _mutate_live_cuda_graph_config_in_place(changes, [])
                self.assertEqual(resolve(self.propose(**changes)), live["cuda_graph_config"])


if __name__ == "__main__":
    unittest.main()
