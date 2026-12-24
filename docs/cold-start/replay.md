# 在同一组输入上回放候选裁决

[当前方案](feasibility.md) · [原始对比](README.md) · [逐文件对照](files.md)

在 `wangcai` 根目录执行下面整个 Bash 代码块。它从本地 Git 读取固定提交，只导出 `redrsi_serve/` 到临时目录。三个 Python 进程各自加载一个版本，并对各项结论作断言。要求同级存在 `redrsi-serve` 仓库，两个仓库均有指定的 Git 对象。无需切换分支、安装引擎、配置模型或调用 API。

回放直接使用各版本的提案转换、CPU 校验、看板、调度器及事务函数。测试数据用于控制分支，所有延迟与吞吐字段都是占位输入。服务进程、精度和速度测量、引擎工作区校验及提交操作使用替身。脚本只验证代码会走哪个分支，不产生实机性能或无损验证结论。

- W 为当前基线，B 为对方改造前的版本，R 为其冷启动版本。先由 W 构造一份历史快照，随后三者分别读取副本。
- 另在 W 和 B 中保持自动声明不变，只切换分类器接收的热通道状态，验证 CPU 契约检查是否因此改变。认领用例只测试三版看板的过期和续租行为，主动续租由回放代码模拟，实际工作流是否续租见[模块判断](modules.md)。
- 调度回放固定时钟，令双方都关闭热更新且队列中已有另一项任务。评测回放单独设定各自并行模式的热通道状态，对同一请求明确指定 `resolved_eval_tier="cold_restart"`，并断言均发生结构性重启。W 和 B 的波次筛选条件满足。
- `probe` 和 `wave` 分别只改变短探针和匹配波次的预设返回值。若某一版跳过该步骤，它不会读取该值。成功、精度失败和整批收益不足三个对照用例用于排除“所有候选都被接受”一类假象。
- W 还单独回放热应用失败后的去重、预填充参数联动和同签名连续重启。后者假设已有兼容且存活的 daemon，模拟进程、身份握手和健康响应，检查停机选项、代次与启动参数。它不验证 GPU 映射。
- W 的源码候选回放还固定了探针和完整负载返回值，独立改变热通道和调用统计，检查 Dead-Branch、统计命令失败与后续符号封禁。这里用模拟的通道状态隔离分支，不代表已实现冷启动观察通道。
- 这是对三个固定版本的行为描述。按最新需求，分级和 GPU 排队应对照 R，评测和历史管理以 W 为基础，在冷启动路径去掉热更新计数和相关规则。

```bash
(
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/W" "$tmp/B" "$tmp/R"
git archive 3fe886c99e183d4bc37497876c088717d0f8f9e3 redrsi_serve | tar -x -C "$tmp/W"
git -C ../redrsi-serve archive 116fd9fb06cf7886c30a89448fed944442d4f2a0 redrsi_serve | tar -x -C "$tmp/B"
git -C ../redrsi-serve archive aa17304c3715f13d3fe1e36210a2ca510aee388c redrsi_serve | tar -x -C "$tmp/R"
cat > "$tmp/replay.py" <<'PY'
"""Offline branch comparison. All service calls and timing inputs are test doubles."""
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from concurrent.futures import Future
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler, _QueuedItem
from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard
from redrsi_serve.orchestration.workflow_helpers import launch_implementation_from_investigation
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner as Runner
from redrsi_serve.runtime.hotswap import EngineHotSwapMixin
from redrsi_serve.engine_taxonomy import (
    classify_engine_modification, verify_submission_eval_tier_contract,
)

label = sys.argv[1]
cold = label == "R"
def check(name, actual, expected_w, expected_r):
    print(name, actual)
    assert actual == (expected_r if cold else expected_w), (label, name, actual)

key = "chunked_prefill_size"
acl = {"allowed_launch_keys": [key], "valid_launch_flags_schema": {key: {}}}
decision = {"action": "propose_candidate", "summary": "test",
            "implementation": {"launch_overrides": {key: 4096}}}
tier = launch_implementation_from_investigation(decision, acl)["eval_mode"]
check("tier", tier, "hot_fast", "cold_restart")

with TemporaryDirectory() as tmp:
    path = Path(tmp)
    if not cold:
        req = PatchRequest("tier", "agent", "schedule", "launch", "test",
                           launch_updates={key: 4096}, declared_eval_tier=tier)
        for channel in (True, False):
            cls = classify_engine_modification(req, path, engine_kind="sglang",
                                               hot_channel_active=channel)
            ok, why = verify_submission_eval_tier_contract(req, cls)
            print("channel", channel, cls.tier, ok)
            assert ok == channel
            if not ok:
                assert "hot_channel_inactive" in why

    claims = SharedOptimizationBoard(path/"claims", "test", "cpu", 1)
    with patch("redrsi_serve.board.time.time", return_value=1000) as clock:
        for scope in ("renewed", "expired"):
            assert claims.try_claim("A", "schedule", scope)
        clock.return_value = 1060
        assert claims.try_claim("A", "schedule", "renewed")
        clock.return_value = 1241
        assert not claims.try_claim("B", "schedule", "renewed")
        assert claims.try_claim("B", "schedule", "expired")
        assert not claims.try_claim("A", "schedule", "expired")
        print("claim expiry and ownership checked")

    runner = Runner.__new__(Runner)
    runner.board = SharedOptimizationBoard(path, "test", "cpu", 1)
    runner.scheduler = NS(engine=NS(engine_kind="vllm", _vllm_control_enabled=True))
    runner.agent_id, runner.role, runner.round_num = "agent_norm", "kernel_norm", 1
    runner.agent_mode, runner.evolver, runner.team_mgr = "parallel", None, None
    runner.engine_dir = path
    parse = runner._parse_proposal_to_patch_request
    a, _ = parse({"launch_overrides": {"max_num_seqs": 64, "skip_server_warmup": False}})
    b, _ = parse({"launch_overrides": {"max_num_seqs": 64}})
    check("same fingerprint", a.normalized_fingerprint() == b.normalized_fingerprint(), False, True)
    rel = "vllm/model_executor/layers/layernorm.py"
    (path/rel).parent.mkdir(parents=True)
    (path/rel).write_text("class Norm:\n    def __init__(self):\n        self.width = 4\n")
    edit = FileEdit(rel, "Norm.__init__", "self.width = 4", "self.width = 8")
    for tier in ("cold_restart", "hot_graph"):
        req = PatchRequest("r", "agent_norm", "kernel_norm", "Norm.__init__", "test",
                           edits=[edit], declared_eval_tier=tier)
        ok, why = runner._validate_candidate_on_cpu(req, {})
        check("constructor " + tier, ok, False, True)
        if not ok:
            assert "CPU Hygiene Gate" in why

    # Each process restores a copy of the very same W snapshot.
    saved = Path(sys.argv[2])
    scope = "launch::max_num_seqs"
    first = PatchRequest("one", "agent", "schedule", scope, "test", launch_updates={"max_num_seqs": 64})
    second = PatchRequest("two", "agent", "schedule", scope, "test", launch_updates={"max_num_seqs": 96})
    if label == "W":
        saved.mkdir()
        origin = SharedOptimizationBoard(saved, "test", "cpu", 1, max_consecutive_no_gain=2)
        origin.set_baseline("base", 2, 1, {}, {})
        origin.record_attempt(first, accepted=False, apply_mode="hot_sched",
                              reject_reason="Insufficient full-bench speedup",
                              eval_telemetry={"measurement_scope": "full_workload"})
    for name in ("shared_board.json", "attempts.jsonl"):
        copy2(saved/name, path/name)
    board = SharedOptimizationBoard(path, "test", "cpu", 1, max_consecutive_no_gain=2)
    assert board.restore_from_existing()
    check("duplicate", bool(board.check_duplicate(first)), True, False)
    board.record_attempt(second, accepted=False, apply_mode="structural_reload",
                         reject_reason="Insufficient full-bench speedup")
    check("stop", board.should_stop()[0], True, False)

    engine = NS(disable_hot_runtime=True, launch_cfg={}, gpu_count=1, gpu_name="cpu",
                model_path=None, speed_requests=1, speed_input_len=1, speed_output_len=1,
                collect_fast_profile=Mock(return_value=[]))
    scheduler = CentralGPUScheduler(engine, Mock(current_commit="base"))
    scheduler._event = Mock()
    try:
        with patch("redrsi_serve.orchestration.scheduler.time.monotonic", return_value=100), \
             patch("redrsi_serve.orchestration.scheduler.compute_roofline_bounds", return_value={}):
            scheduler._last_dispatch_finished = 100
            scheduler._ready_q.put(_QueuedItem(2, 1, b, Future(), queued_at=99))
            scheduler._schedule_profile()
            scheduler._maybe_profile()
            check("profile now", engine.collect_fast_profile.called, False, True)
    finally:
        scheduler.stop(wait=True)

    for failure in ("none", "golden", "probe", "wave", "gain"):
        e = EngineHotSwapMixin()
        e.engine_dir, e.run_dir, e.engine_kind = path, path, "sglang"
        e.disable_hot_runtime = cold
        e._hook_supported, e._server_dirty = not e.disable_hot_runtime, False
        e.golden_speed_inputs, e.speed_concurrency = [[1]], 1
        e.best_wave_ms = 1
        e._run_speed_subset = Mock(return_value={})
        e.launch_cfg, e.env_overrides, e.prefill_overrides, e.decode_overrides = {}, {}, {}, {}
        e.decode_host, e.peer_hosts = "", []
        e._validate_engine_workspace = Mock()
        e.current_git_head, e._git_commit_accepted = Mock(return_value="base"), Mock(return_value="new")
        e.stop_server, e.start_or_restart_server = Mock(), Mock()
        e.refresh_accepted_runtime_launch, e._needs_decode_graph_recapture = Mock(), Mock(return_value=False)
        e._run_golden_accuracy = Mock(return_value=(failure != "golden", "fixture", [], b""))
        e.slo_contract, e.best_probe_ms = {"max_error_rate": 0}, 0
        sample = {"latency_ms": 2 if failure == "gain" else 1, "output_tok_s": 1, "error_rate": 0}
        e._run_probe_once = Mock(return_value=dict(sample, error_rate=int(failure == "probe")))
        e._run_speed_once = Mock(return_value=sample)
        e._run_matched_wave_screen = Mock(return_value=dict(sample, latency_ms=2 if failure == "wave" else 1))
        req = PatchRequest("t", "agent", "global_coordinator", "launch", "test",
                           launch_updates={"mem_fraction_static": 0.8}, resolved_eval_tier="cold_restart")
        result = e.apply_verify_and_commit_or_revert(req, {}, current_best_ms=2)
        assert result["apply_mode"] == "structural_reload"
        assert e.start_or_restart_server.called
        check(failure, result["accepted"], failure == "none", failure in ("none", "probe", "wave"))
        if not result["accepted"]:
            assert {"golden": "Lossless accuracy", "probe": "FastProbe",
                    "wave": "MatchedWave", "gain": "Insufficient full-bench"}[failure] in result["reject_reason"]
        print("  ", " -> ".join(result["eval_telemetry"]["phases_sec"]))

    if label == "W":
        from redrsi_serve.sglang_hot_hook import _apply_hot_sched
        from redrsi_serve.runtime.lifecycle import EngineLifecycleMixin
        from dataclasses import replace
        from threading import Event

        old = SharedOptimizationBoard(path/"hot-failure", "test", "cpu", 1)
        old.set_baseline("base", 2, 1, {}, {})
        change = PatchRequest("hot", "agent", "schedule", "launch", "test",
                              launch_updates={key: 16384}, declared_eval_tier="hot_fast")
        old.record_attempt(change, accepted=False, apply_mode="hot_sched",
                           reject_reason="Runtime exception (rolled back): hot_sched failed")
        restored = SharedOptimizationBoard(path/"hot-failure", "test", "cpu", 1)
        assert restored.restore_from_existing()
        retry = replace(change, req_id="cold", declared_eval_tier="cold_restart",
                        resolved_eval_tier="cold_restart")
        assert restored.check_duplicate(retry)
        print("hot apply failure still blocks cold retry")

        baseline = dict(chunked_prefill_size=8192, max_prefill_tokens=8192)
        hot = _apply_hot_sched(NS(**baseline), {"updates": change.launch_updates})
        assert hot["applied"] == dict(chunked_prefill_size=16384, max_prefill_tokens=16384)
        # Reuse the mock transaction from the last case above. Stop at the golden gate.
        e.launch_cfg = dict(baseline)
        e._run_golden_accuracy = Mock(return_value=(False, "stop here", [], b""))
        commands = []
        e.start_or_restart_server = lambda: commands.append(EngineLifecycleMixin._dict_to_cli_flags(e.launch_cfg))
        res = e.apply_verify_and_commit_or_revert(retry, {}, current_best_ms=2)
        assert "Lossless accuracy gate" in res["reject_reason"] and e.launch_cfg == baseline
        assert commands == [["--chunked-prefill-size", "16384", "--max-prefill-tokens", "8192"]]
        print("hot scheduler", hot["applied"], "cold launch", commands[0])

        svc = EngineLifecycleMixin()
        svc.engine_dir = svc.run_dir = path
        svc.engine_kind, svc.decode_host, svc.peer_hosts = "sglang", "", []
        svc.accelerator_profile, svc.port = {"vendor": "nvidia"}, 30000
        svc._stop_requested, svc.baseline_startup_sec = Event(), 0
        svc.resident_prefill_capacity, svc.launch_cfg = 0, dict(baseline)
        svc.stop_server, svc.build_env = Mock(), dict
        svc._launch_module_args = lambda: ["mock-server"]
        svc._supports_sglang_ipc_weight_cache = Mock(return_value=True)
        svc._weight_cache_procs = [Mock(poll=Mock(return_value=None))]
        svc._weight_cache_sig = svc._compute_weight_cache_sig(baseline)
        for k, v in dict(tp_size=2, dtype="float16", quantization="fp8").items():
            assert svc._compute_weight_cache_sig({k: v}) != svc._weight_cache_sig
        for k, v in dict(revision="v2", attn_cp_size=2, moe_dense_tp_size=2,
                         fp8_gemm_runner_backend="triton").items():
            assert svc._compute_weight_cache_sig({k: v}) == svc._weight_cache_sig
        svc._send_hook_cmd = lambda cmd, timeout: (True, dict(
            hook_active=True, run_dir=str(path), generation=svc._generation_id))
        generations = set()
        with patch("redrsi_serve.runtime.lifecycle._resolve_engine_hook", return_value=Mock()), \
             patch("redrsi_serve.runtime.lifecycle.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = None
            for size in (8192, 4096):
                svc.launch_cfg[key] = size
                svc.start_or_restart_server()
                generations.add(svc._generation_id)
                svc.stop_server.assert_called_with(keep_weight_cache=True)
                argv = spawn.call_args.args[0]
                assert argv[argv.index("--weight-cache-mode") + 1] == "client"
            assert len(generations) == 2 and spawn.call_count == 2
        print("new generations, keep_weight_cache and client flags checked")

        from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver
        rel = "candidate.py"
        edit = FileEdit(rel, "forward", "x + 0", "x")
        source_req = PatchRequest("src", "agent", "model_layer", "candidate:forward",
                                  "example", edits=[edit])
        # All service calls are mocked. Exercise the real W evaluation and rollback branches.
        def source_case(restart, channel, counts, freeze_ok=True):
            (path/rel).write_text("def forward(x): return x + 0\n")
            actions = []
            def hook(cmd, **kwargs):
                actions.append(cmd["action"])
                if cmd["action"] == "freeze_stats" and not freeze_ok:
                    return False, {"error": "unavailable"}
                return True, {"call_counts": counts}
            e._send_hook_cmd = hook
            e._hook_supported, e._server_dirty = channel, False
            e.requires_structural_reload = Mock(return_value=restart)
            e.model_introspection, e.golden_probe_inputs = {}, [[1]] * 4
            e.start_or_restart_server, e.failure_diagnostics = Mock(), Mock(return_value={})
            e._run_golden_accuracy = Mock(return_value=(True, "fixture", [], b""))
            sample = dict(latency_ms=1, output_tok_s=1, error_rate=0)
            e._run_probe_once = Mock(return_value=sample)
            e._run_matched_wave_screen = Mock(return_value=sample)
            e._run_speed_once = Mock(return_value=sample)
            req = replace(source_req, resolved_eval_tier="cold_restart" if restart else "hot_graph")
            outcome = e.apply_verify_and_commit_or_revert(
                req, {rel: "def forward(x): return x\n"}, current_best_ms=2)
            assert e._run_probe_once.called and e.start_or_restart_server.called == restart
            assert e._run_speed_once.called == e._run_matched_wave_screen.called == outcome["accepted"]
            return outcome, actions

        zero = {"candidate:forward": 0}
        dead, _ = source_case(False, True, zero)
        assert "Dead-branch fast reject" in dead["reject_reason"]
        assert source_case(False, True, {**zero, "candidate:other": 1})[0]["accepted"]
        empty, actions = source_case(True, True, {})
        assert empty["accepted"] and {"reset_stats", "freeze_stats", "get_stats"} <= set(actions)
        failed, _ = source_case(True, True, {}, freeze_ok=False)
        assert "Cannot detach diagnostic counters" in failed["reject_reason"]
        clean, actions = source_case(True, False, {}, freeze_ok=False)
        assert clean["accepted"] and not actions
        print("zero, mixed, empty, freeze failure and no-counter paths checked")

        ev = WorkflowAndFleetEvolver(path/"evolution")
        ev.record_attempt_outcome(agent_id="agent", role=source_req.role,
            target_scope=source_req.target_scope, accepted=False, speedup_pct=0,
            after_tok_s=None, reject_reason=dead["reject_reason"],
            eval_telemetry=dead["eval_telemetry"], current_commit="base")
        other = replace(source_req, edits=[replace(edit, replace_code="x * 1")])
        assert source_req.normalized_fingerprint() != other.normalized_fingerprint()
        assert ev.check_dead_symbol_preflight(other.all_edits())
        assert not ev.check_dead_symbol_preflight(other.all_edits() + [FileEdit(rel, "other")])
        print("a different proposal on the same symbol is blocked independently of fingerprint")
PY
for snapshot in W B R; do
    echo "$snapshot"
    (cd "$tmp/$snapshot" && PYTHONPATH=. python3 -B "$tmp/replay.py" "$snapshot" "$tmp/history")
done
)
```
