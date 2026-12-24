# wangcai 冷启动运行说明与设计依据

**`wangcai-coldstart` 已将单一冷启动等级和 GPU 排队策略接入控制器。** 每个通过预检并取得 GPU 锁的候选都由新服务进程加载。独立的 SGLang IPC Weight Cache Daemon 可以跨进程保留兼容的权重。遇到不兼容的候选，改用新权重或完整加载，继续评测同一份修改。

这能绕开热替换、运行中修改调度参数和原地重捕获 CUDA Graph 的失败。CPU 准入、真实启动、精度和性能筛选仍可能拒绝候选。判断改造是否有效，应先看原先卡在热应用的合法候选能否到达数值检查，再看固定时间内完成了多少有效评测。启动开销可能抵消一部分收益。

## 在本分支运行

`start` 的 parallel、serial 和 direct 都使用新 Worker。`--allow-cold-restart` 只为兼容已有脚本保留。`--weight-resident-only` 和非零 `--resident-prefill-capacity` 已不适用。默认使用新目录，旧热更新实验仍可通过 TUI 或 Web 查看。

配置好求解器接口和模型路径后，可使用以下命令。在本机将 `SERVING_PYTHON` 指向 `/host/deploy/.venv/bin/python`。

```bash
./redrsi-serve start --model "$MODEL_PATH" --engine-src auto --engine-kind sglang \
  --python-bin "$SERVING_PYTHON" --minimal-baseline --max-minutes 30 --daemon
./redrsi-serve tui --lang zh --once
```

- 自动使用独立 SGLang IPC Weight Cache Daemon。要做完整加载对照，在新实验中增加 `--launch-json '{"weight_cache_mode":"off"}'` 或设置 `OPEN_RSI_DISABLE_WEIGHT_CACHE_DAEMON=1`。
- 仅支持已验证协议的单机 NVIDIA SGLang 组合，包括未量化和符合条件的分块 FP8。多机、1P1D、vLLM、自定义启动、原生扩展和无法确认共享权重安全的源码修改默认完整加载。源码检查相对于首次 IPC 基线，覆盖已接受修改和当前候选。目前只允许部分可识别为只读的 `forward*` 计算改动复用。已接受的不兼容改动也会影响后续候选。
- `shared_board.json` 中 `evaluation_mode=cold_only`。查看 `latest_weight_cache.ready`、`generation`、`mode`、`reason`、`startup_sec`。启动成功的 `hit` 表示同一组 daemon 映射到新 Worker，`rebuilt` 表示首次创建或失配后重建，`full` 表示完整加载。IPC 路径还记录各 rank 的进程身份。每次尝试的详细记录在 `attempts.jsonl` 的 `attempt.eval_telemetry`。启动失败不可算作缓存命中。
- `golden_reached_count` 统计到达数值检查的候选，`full_benchmark_count` 统计返回完整测量数据的候选，`execution_failure_count` 单独统计未能裁决的执行故障。明确的 IPC 启动故障允许同一候选完整加载重试一次。失败时回滚源码、参数、环境和原生扩展。回滚未完成会停止派发。
- 续跑时在同一命令中加入 `--resume-dir /path/to/cold-run`，沿用原模型、引擎、拓扑、负载、Agent 模式、权限、最低增益和冻结参考包。首次使用外部包时保存绝对路径，续跑时也可显式传入同一摘要的 `--reference-pack`。尚无采纳提交时须重传非空的初始 `--engine-env-json`。续跑前校验 Git 版本和已跟踪文件，随后恢复最佳波次、历史账本和经验。新预算记录在 `resume_budget_minutes`，保留初次搜索的比较时间窗。
- 并发预检和 Agent 源码调查读取 `native_preflight/source/<commit>` 中的已接受快照，避免把评测中的临时修改当作基准。每个查阅过的版本会多占用一份源码空间。同名原生扩展按内容隔离，导出只包含已接受版本，二进制仍要求兼容的设备和运行环境。

下文按改造前快照解释设计依据。W 指 `wangcai@3fe886c`，R 指 `redrsi-serve@aa17304`。引用的行号对应这些固定快照。另见[逐文件对照](files.md)、[原始模块对比](modules.md)和[差分回放](replay.md)。

## 六项取舍

| 要求 | 本分支做法 | 关键边界 |
|---|---|---|
| 复用显存权重 | 沿用 W 的独立 daemon 和 `--weight-cache-mode client` | 每次更换 Worker。复用须验证权重兼容性和各 rank 命中。重建缓存或完整加载只影响执行耗时。 |
| Agent 单一等级 | 提案、预检、排队和运行统一 `cold_restart` | 移除冷热声明冲突、热优先配额和热更新命令。IPC 是否命中由执行器处理，不交给 Agent 选。 |
| 保留搜索空间 | 保留 W 的角色、权限、参数、源码、原生扩展、环境、拓扑、阶段覆盖及冻结项 | 将原本借热能力表达的角色边界写成独立准入规则。既要放行原来的合法算子修改，也要维持原有权限限制。 |
| GPU 采用 R | CPU 并行预检，普通候选同一成本类别，GPU 互斥串行执行 | 同成本按就绪序号，等待满 60 秒的任务优先按序处理。接受后按 R 的冷模式尽早刷新 Profiler。 |
| 简化 W 评测 | 保留基线校准、冻结参考、预热、FastProbe、条件性 MatchedWave、正式计分和收益门槛 | 跳过 Dead-Branch 及热替换调用计数。保留进程、配置和加载检查。 |
| 简化 W 看板与经验 | 沿用原账本、候选指纹、早停、任务笔记、知识库和工作流演化 | 去掉热更新规则、符号黑名单及相关裁撤。旧实验保留原始记录，未评测的执行故障不应成为策略负经验。 |

## 为什么改一个开关不够

- W 的 `--allow-cold-restart` 只放宽驻留限制。切换到 `serial` 或 `direct` 还会改变团队编排。见 `run.py:78–106,139–149,189–209`。
- W 的 `disable_hot_runtime=True` 同时影响 IPC、身份和观测通道、部分 SGLang 适配、非 minimal 基线优化以及 MatchedWave。见 `runtime/lifecycle.py:163–164,427–431`、`runtime/workspace.py:562–585,634–637`、`runtime/hotswap.py:656–665`。R 的 `runtime/hotswap.py:415–419` 还会提前停服，照搬到 W 会让原本能保留的 daemon 一起退出。
- 如果仅把所有候选标成冷启动，又保留观测握手，W 会把握手成功当成可热更新。原角色门槛、大模型冷启动限制和冷热配额仍可在入队前拒绝合法策略。见 `nested_workflow.py:300–359`、`orchestration/scheduler.py:445–575`。

应把「应用候选」「权重复用」「运行观测」分开。应用候选只有重启一条路径。保留身份校验、实际配置回读、Profiler 和测量需要的缓存清理。禁止 `hot_code`、`hot_sched` 和热事务的 `commit`、`revert`。保留 Git 接受提交和文件回滚。W 预填充容量预留会在启动后用 `hot_sched` 恢复实际预算，需改为直接以最终预算启动，见 `runtime/lifecycle.py:628–647`。

## 权重何时可以留在显存

W 已在 `runtime/lifecycle.py:412–625` 实现签名检查、独立 daemon 拉起、同签名保留及 client 启动。本机 SGLang 的 `arg_groups/fields/model.py:371–391` 说明，引擎内启动的 `daemon` 会随引擎退出，只有独立进程配合 `client` 才适合这里的连续重启。

| 候选或运行情况 | 权重处理 | 需要确认的事实 |
|---|---|---|
| 仅调整调度、批量、预填充大小，或已确认只读权重且不改变布局的计算代码 | 保留 daemon，新 Worker 用 client 连接 | Worker 代次更新，权重进程和设备对应不变，所有主模型 rank 实际映射成功，候选配置或源码确实生效。 |
| 模型版本、GPU 映射、并行切分、dtype、量化、布局或加载后端变化 | 先退客户端，再按新配置重建支持的 daemon，或完整加载 | daemon 与 Worker 收到相同的权重相关参数和代码。旧权重不能继续使用。 |
| 改动涉及加载器、权重后处理、可能原地写共享参数，或无法证明安全 | 优先使用独立完整加载，禁止接触原共享权重 | 保证候选加载逻辑实际执行，拒绝后不会污染已接受版本。此规则也适用于后续继承了该代码的候选。 |
| IPC 不受支持、不可连接、配置不匹配或某个 rank 失效 | 停掉依赖故障缓存的 Worker，确认释放不兼容缓存后，以同一候选关闭 IPC 完整加载 | 对明确的 IPC 故障限次重试，记录原因。不要删掉候选参数、降低基线配置，或把第一次 IPC 错误直接送入拒绝账本。 |

这里的处理方式对 Agent 都是同一个 `cold_restart`。复用只节省重复读取、处理及传输权重的开销。新 Worker 仍重新导入代码、初始化通信和 KV 池、按需捕获图及预热。无需每轮清空有效编译缓存。

**兼容性要覆盖源码和实际参数。** W 的签名能区分 TP、dtype、量化等，但没有覆盖 `revision`、`attn_cp_size`、`moe_dense_tp_size`、`fp8_gemm_runner_backend` 等。SGLang 0.5.22 的该内部字段对应 CLI 参数 `--fp8-gemm-backend`。SGLang 的 `weight_cache/protocol.py` 另有逐 rank 配置校验，可捕获其中部分差异，无法替代候选代码审查。只扩展签名也不够，启动 daemon 时还要传入这些参数。判断应基于当前接受版本叠加候选后的完整状态。

**IPC 有明确的适用范围。** W 现有路径要求 NVIDIA、支持 IPC 的 SGLang、非自定义启动、未设置 `decode_host` 等条件。已安装版本允许未量化及符合条件的分块 FP8。多机和分离部署不能直接假定命中，未获验证时走完整加载。投机解码与 IPC 在原生版本有互斥限制。W `engine_taxonomy.py:921–959` 有兼容补丁，当前安装版的两处补丁位置均可匹配。需单独识别主模型和草稿模型，防止主模型失配时保留一份显存权重又回退加载另一份。

**先退客户端，再释放失效的 daemon。** SGLang `weight_cache/ipc_loader.py:152–225,309–382` 用新建的模型结构映射已有权重，跳过重复后处理。daemon 死亡会使地址失效，客户端有存活监控。`model_executor/model_runner_components/weight_updater.py:159–172` 明确指出原地写入能污染共享主副本。W `runtime/lifecycle.py:1007–1027` 默认先停 daemon，需调整顺序。正常退出和异常恢复都要核验本次运行的 launcher、各 rank 的进程身份和设备归属。不能仅按进程存活、文件数或 HTTP 健康响应判断命中。

## 保住原搜索空间和评测的三个关键点

### 1. 让候选在新进程中真正生效

按 W 原角色、可编辑文件和符号、CLI schema、环境及拓扑权限验证。去掉热执行依赖，不因改成冷启动而自动开放原来禁止的初始化编辑。检查 `governance/sandbox.py:291–333,670–744`、`orchestration/workflow_helpers.py:341–361` 及 `nested_workflow.py` 的提案和提示。旧提案的热等级仅供追溯，不再触发冷热契约拒绝。

**CPU 回放发现一个参数联动差异。** 给定 `chunked_prefill_size` 和 `max_prefill_tokens` 都为 8192，仅把前者提到 16384。调用 W `sglang_hot_hook.py:751–767` 的调度函数，模拟调度器的两项值都变为 16384。调用 W `runtime/hotswap.py:431–455` 的重启事务并拦截启动参数，传入的是 `--chunked-prefill-size 16384 --max-prefill-tokens 8192`。这验证了控制器的差异，引擎解析后的实际值还需回读。

建议将需要保留的联动规则放到启动前统一计算，候选显式设置优先。CPU 预检、出队复核、启动、接受持久化和恢复都用同一份有效配置，保留原始请求用于指纹和审计。还要覆盖图批量上限与捕获列表、全局设置与已有 Prefill/Decode 覆盖的优先级，见 `sglang_hot_hook.py:674–692,724–739`、`runtime/lifecycle.py:858–880`。原生扩展按源码和编译参数隔离，避免同名产物覆盖已接受版本，见 `runtime/workspace.py:801–854`。

### 2. 按 R 调度 GPU，精简 W 的评测流程

采用 R `orchestration/scheduler.py:175–184,374–389,457–459,625–635,683–732` 的普通候选排队策略。出队时基于最新接受版本重做权限和无效改动检查。诊断探针与评测共用 GPU 锁。长时间排队和重启期间续租目标，并检查续租结果，参考 R `nested_workflow.py:913–929` 和 W `board.py:348–365`。

基线仍校准 FastProbe、适用的 MatchedWave 和完整负载。候选依次经过冻结 Golden、适用的非计时预热、FastProbe 错误检查、按原条件触发的 MatchedWave、完整 Benchmark 和原收益门槛。见 W `runtime/workspace.py:624–642`、`runtime/hotswap.py:528–748`。一次候选的这些阶段共用同一代新 Worker，启动耗时单列，不进入正式吞吐分数，仍占用探索预算。

#### Dead-Branch 在检查什么

W 热替换代码时给可包装的 Python 函数挂计数器。它累计图捕获和普通执行期间的调用，预热后的 `reset_stats` 只清空单独的 eager 计数。FastProbe 结束后，`freeze_stats` 撤掉包装器。对有源码修改且热通道可用的请求，如果取得的累计计数字典非空，并且里面的计数全部为零，Gate 4B 就提前拒绝。纯参数修改不走这道门。见 `sglang_hot_hook.py:108–125,457–534,1073–1093`、`runtime/hotswap.py:547–642`。

它能省掉一部分明显没走到目标代码的评测，但证据只到短探针结束。例如，函数只在正式负载的大批量下执行，短探针可能观测不到。SGLang 的状态文件还由 TP rank 0 写入，不能据此证明所有 rank 的执行情况，见 `sglang_hot_hook.py:383–395`。代码与配置联合优化时，某个 Python 函数未调用也不能否定配置收益。

**建议在冷启动路径直接跳过这套计数。** 每轮新进程原生导入代码，无需重建热替换包装器。不要发送 `reset_stats`、`freeze_stats`、`get_stats`，也不生成伪零计数或死分支警告。身份、实际参数、代码和扩展版本、权重加载证据仍需检查。Profiler 可提示哪些路径值得优化，采样未命中不作为硬拒绝依据。

[固定输入回放](replay.md)使用 W 的评测事务，模拟服务、统计返回和测速。以下都是控制流结果。

| 模拟条件 | W 当前结果 |
|---|---|
| 热替换后有计数，全部为零 | 在 MatchedWave 和全量测量前拒绝 |
| 一个计数为零，另一个非零 | 继续波次和全量测量 |
| 结构重启后统计为空，计数命令成功 | 继续评测，但仍发送计数命令 |
| 同一结构重启，仅让 `freeze_stats` 失败 | 在正式测量前以运行异常退出 |
| 同一结构重启，评测函数看不到热通道，保留波次校准和筛选 | 不发送计数命令，正常完成 FastProbe、MatchedWave 和全量测量 |

代价是未执行到目标代码的候选可能占用更多 GPU 时间，也可能因测量噪声误晋级。继续保留原有无效配置检查和收益门槛。跳过 Gate 4B 不会放宽数值容差，也不保证每个候选都进全量。FastProbe 仍检查错误率，MatchedWave 在适用时仍可按性能提前拒绝。

### 3. 保留历史与经验，移除热更新对后续探索的影响

**候选去重和符号封禁的范围不同。** 回放中，两个改法的候选指纹不同，但首次全零拒绝会使同一函数的第二个改法在 CPU 预检被挡下。W 当次运行中的跨 Agent 封禁会在所有编辑目标均命中时生效。即使跳过 Gate 4B，演化模块仍会从其他拒绝携带的全零计数生成封禁，因此要一起停用。

| 模块 | 保留 | 冷启动路径去掉或调整 |
|---|---|---|
| 共享看板 `board.py:445–494,641–684` | 接受与拒绝记录、已验证的最佳版本、GPU 状态、任务认领、同一补丁去重和早停 | 去掉 `dead_path_hits`、重绑定计数和冷热参数分类。执行故障单独记录，不充当性能无增益。 |
| 演化 `workflow_evolution.py:167–194,277–299,418–430` | Profiler 瓶颈选人、拓扑适配、按实际结果调整团队、协同线索和语法纠错 | 关闭死符号预检、全零自动封禁、热替换规则及死路径裁撤条件。 |
| Agent 上下文 `nested_workflow.py:300–303,516,724,968–1024`、`orchestration/team.py:102–108,142,193` | 已验证的策略、配置约束、调度信息和失败原因 | 删除禁改函数提示、优先热更新指令和基于计数的负面反馈。动态增员 `hot_plugged` 和性能热点 `hotspots` 继续保留。 |
| 笔记与经验库 `investigator.py:105–130`、`skills_kb.py:44–85,118–142` | 已接受经验、可复核的精度或性能失败、待查线索 | 热应用失败、仅由计数产生的拒绝和临时 IPC 故障只留执行日志，不写作已证伪假设。 |
| 展示 `web_dashboard.py:282–328`、`data/observatory.html:564–568`、`gui.py:37,77` | 收益曲线、实际评测阶段、队列、Agent、提交和失败详情 | 隐藏热评测耗时和死符号数量。优先展示实际重启耗时、权重加载方式、到达 Golden 和完成全量的候选数量。 |

W `governance/contracts.py:69–92` 的指纹不含执行等级。`board.py:150–158,445–494` 会把部分失败恢复到去重表。CPU 模拟确认，一条已归档的 `hot_sched` 应用失败，在改成冷启动声明后仍能命中旧指纹。

- 建议首次冷启动用空白运行目录，旧运行只读保存。即使未指定恢复，复用原目录也可能读回任务笔记和同场景知识库，见 `investigator.py:63–75`、`skills_kb.py:44–79`。同一冷启动协议内继续正常续跑。
- 若要找回漏评策略，可从旧 `attempts.jsonl` 提取明确热应用失败、计数命令失败或仅因 Dead-Branch 被拒的请求，在可重建的父版本上单独复验。保留已实测的精度失败、FastProbe 请求错误、波次拒绝和全量无增益，不按 `hot_*` 标签批量清除历史。
- 新运行中，IPC 失败的重试放在同一次候选事务内。拒绝后停止候选进程，恢复源码、扩展、配置和对应权重状态。下一候选可直接从已恢复的版本启动。Profiler、算子诊断或 `--keep-server-alive` 需要服务时，先恢复并核验已接受版本。回滚不完整时停止派发。

## 验证现状与验收顺序

本机已完成控制面测试和演示。新增的 CPU 检查使用临时 Git 仓库、子进程、Unix socket 和评测替身，覆盖重启、权重映射证明、回滚、准入、并发、早停、续跑、导出和看板。另在隔离的 SGLang 0.5.22 副本中验证实际 CLI 解析、双 rank CPU 张量映射和版本失配识别，模拟了 GPU 平台、模型构造和并行运行时。未验证真实 CUDA 显存共享、真实模型数值结果和重启提速。`demo --once` 仅提供模拟看板。

```bash
PYTHONPATH=. python3 -m unittest discover -s tests
./redrsi-serve demo --once
PYTHONPATH=. python3 -m unittest discover -s checks
```

有模型、求解器和 GPU 资源后，按以下顺序验收。

1. **先验证能否消除漏评。** 固定一组此前热更新失败但符合 W 准入规则的请求，逐项核对改动生效和是否进入 Golden。分别记录预检、应用、启动、精度、诊断和性能阶段的结果。不要只比较接受率。
2. **再验证共享权重正确性。** 用同一模型和参考包对照完整加载与 IPC。连续运行兼容候选，检查新旧 Worker、daemon 身份以及每个 rank 的加载证据。覆盖拓扑变化、故障回退和拒绝后再次加载已接受版本。
3. **最后验证评测和探索效率。** 新冷启动路径不调用热计数命令，旧死符号不阻挡新补丁。固定输入独立验证 Golden、FastProbe、MatchedWave 和全量收益门槛。实机分开记录启动、预热、评测耗时，在相同预算下比较到达 Golden 和完成正式测量的不同候选数量。
