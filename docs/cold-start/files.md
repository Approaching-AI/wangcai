# 逐文件对照

[当前方案](feasibility.md) · [原始对比](README.md) · [离线回放](replay.md)

按相对路径核对 Git 文件模式和完整 blob 对象 ID。W 指 wangcai 的 `3fe886c`，R 指 redrsi-serve 的 `aa17304`，B 指 R 冷启动改造前的 `116fd9f`。表内对象 ID 只展示前十位。所有同路径文件的模式均一致。

- **R 变化** 表示 W 与 B 一致，可直接在 B 到 R 的差异中查到这项改动。
- **W 差异** 表示 R 与 B 一致，不能归因于冷启动。
- **两侧差异** 表示 W、B、R 三者不同，需按代码段判断。这里比较快照，不假定共同的 Git 祖先。
- 增删行相对 W 计算，方向为 W → R，单侧文件的缺失用破折号表示。结论列从保留 W 语义的角度说明取舍。

## 差异路径

共有 77 项，其中同名不同 51 项、仅 W 有 18 项、仅 R 有 8 项。

### RSI 实现（35）

| 路径 | 状态与归因 | W → R 对象 ID | 增删行 | 实现影响与建议 |
|---|---|---|---|---|
| `redrsi_serve/base_optimizations.py` | 仅 W · W 差异 | `3692c8b540` → `—` | +0 / −1149 | W 的 Day-0 源码优化入口，含 SGLang 调度、采样、昆仑算子、vLLM 与 Ascend。保留，是否启用应由基线决定。 |
| `redrsi_serve/board.py` | 不同 · R 变化 | `6e4bd236d4` → `2a7c5084b4` | +209 / −61 | R 区分审计和决策记录，重算拒绝索引、连续无增益和 Agent 生命周期。保留 W 的去重与早停输入。 |
| `redrsi_serve/bootstrap.py` | 不同 · 两侧差异 | `a1f8239aa8` → `7b204b2e7a` | +17 / −32 | R 限制修复提交的路径，隔离失败直接退出。安全回退会清空加载参数。仅借鉴路径隔离，保留 W 的量化、dtype 等保护。 |
| `redrsi_serve/cold_runtime.py` | 仅 R · R 变化 | `—` → `07a2e5507b` | +253 / −0 | R 集中定义每代缓存、启动参数清理、候选归一化、历史过滤。只抽取执行相关部分，避免改写原请求和历史。 |
| `redrsi_serve/data/workflow_policy.json` | 不同 · R 变化 | `1dc455a49c` → `7af9822506` | +3 / −3 | 六步流程和 ROI 首条相同。R 更换策略版本，删除驻留实验和筛选边界提示。保留 W 的提示契约。 |
| `redrsi_serve/deliverable.py` | 不同 · R 变化 | `07d9f09c4f` → `c97537e596` | +2 / −0 | R 导出时清除特定观测扩展及其 profiler 配置。可借鉴，限于控制器注入的字段。 |
| `redrsi_serve/device_observer.py` | 不同 · W 差异 | `e1a39ff039` → `20a63258cf` | +6 / −61 | R 仅从 nvidia-smi 取样，缺少 W 的昆仑、昇腾和可选采样工具路径。保留 W 的观测覆盖。 |
| `redrsi_serve/doctor.py` | 不同 · W 差异 | `544e5a402e` → `33d9154db6` | +1 / −21 | R 缺少 PPU、昆仑推荐逻辑和准备引擎的建议命令。保留 W 的探测结果。 |
| `redrsi_serve/engine.py` | 不同 · R 变化 | `965c3cbaf6` → `d3dc27837d` | +8 / −6 | R 构造时强制关闭热更新、驻留和 prefill 预留，调用方无法恢复。建议增加独立执行参数并保留默认行为。 |
| `redrsi_serve/engine_taxonomy.py` | 不同 · R 变化 | `6e9f9a51b7` → `61b29b4ab0` | +51 / −0 | R 新增按后端和 ACL 过滤的优化指南。原分类和契约函数仍在，但冷路径绕过它们。保留 W 调用链。 |
| `redrsi_serve/governance/roofline.py` | 不同 · W 差异 | `23f1bb978c` → `d827dfba54` | +0 / −9 | R 缺少 W 的 PPU 和昆仑设备规格，会影响特定平台的 SOL 估计。保留 W。 |
| `redrsi_serve/governance/sandbox.py` | 不同 · 两侧差异 | `d8bb719dad` → `3b27f0406a` | +8 / −28 | R 在校验前改写请求、放开部分初始化编辑，另有符号链接保护。保留 W 的角色和后端约束，单取路径保护。 |
| `redrsi_serve/gui.py` | 不同 · R 变化 | `03864ac7c9` → `9bf5ced765` | +2 / −1 | R 按模式用 cold_only 替换探针一栏。保留真实诊断数据，另标记实际执行方式。 |
| `redrsi_serve/investigator.py` | 不同 · R 变化 | `ea15120678` → `5ef897ebda` | +36 / −12 | R 过滤笔记及历史建议，按可用性公布工具，冷路径不接驻留探针。改变 Agent 获取的证据。 |
| `redrsi_serve/native_environment.py` | 不同 · W 差异 | `74a5ba6bd8` → `4d909f6b6e` | +5 / −82 | R 缺少 W 的 PPU 库和昆仑 XPU、BKCL 环境处理。保留 W 的环境初始化。 |
| `redrsi_serve/nested_workflow.py` | 不同 · R 变化 | `5e97a7ea3d` → `32a7efe75b` | +105 / −129 | R 改变提案解析、提示、微探针、分层预检、反馈和记忆。保留 W，不能只看六步名称是否相同。 |
| `redrsi_serve/operator_probe.py` | 不同 · W 差异 | `7e9576fa14` → `cbee1bbaf6` | +0 / −4 | 仅 PPU 的说明注释有差异。探针在 R 被停用发生在调用方。 |
| `redrsi_serve/orchestration/llm_client.py` | 不同 · W 差异 | `1ff9b48568` → `b21f5fe004` | +3 / −31 | W 处理禁用思考、服务商不兼容和截断后重试。R 使用旧版请求体。保留 W，避免改变求解器回答。 |
| `redrsi_serve/orchestration/scheduler.py` | 不同 · R 变化 | `23dbec270e` → `bbe69e0cf7` | +46 / −20 | R 让请求共用冷启动类别，修改老化、限流、采样时机及失败停派。仅借鉴回滚失败停派等安全措施。 |
| `redrsi_serve/orchestration/team.py` | 不同 · 两侧差异 | `6d0cd0b8c7` → `fca6584596` | +37 / −32 | R 变更协调员任务、静态队伍分支、移除角色所依据的统计和导入方式。W 还有后端扩展提示。保留 W 的编排。 |
| `redrsi_serve/orchestration/workflow_helpers.py` | 不同 · R 变化 | `419a824665` → `09c9d28d33` | +8 / −8 | R 清理启动字段并强制快速生成的提案声明 cold_restart，过滤历史失败。改变分层和上下文。 |
| `redrsi_serve/retest.py` | 不同 · R 变化 | `923f4588a7` → `66d0384e24` | +2 / −0 | R 拒绝预留 prefill 的参数。W 已能独立复测两臂，需另核对参考包及缓存条件。 |
| `redrsi_serve/run.py` | 不同 · 两侧差异 | `0f94318fc9` → `b66c0ed55b` | +74 / −34 | R 只提供 cold_only，改动恢复、退出和工作区校验，缺少 W 的后端与基础优化选项。保留 W 主流程和默认模式。 |
| `redrsi_serve/runtime/__init__.py` | 不同 · R 变化 | `44fcea8806` → `49a7f05e51` | +2 / −2 | 仅修改模块说明，导出接口相同。 |
| `redrsi_serve/runtime/hardware.py` | 不同 · W 差异 | `6af99ec155` → `15f0ac468d` | +1 / −107 | R 缺少 W 的昆仑和 PPU 识别及设备信息。保留 W，避免后端和编译策略变化。 |
| `redrsi_serve/runtime/hotswap.py` | 不同 · 两侧差异 | `6a046c5f67` → `fe8dd44470` | +144 / −85 | R 强制重启，跳过筛选，新增整批预热与完整性检查，分步回滚。只提取停启和恢复，保留 W 的裁决路径。 |
| `redrsi_serve/runtime/lifecycle.py` | 不同 · 两侧差异 | `853d3884d0` → `b42cbe3eab` | +69 / −188 | R 隔离每代缓存，禁权重守护和预取，调整超时、清理和控制动作。结合 W 设备适配移植，并验证远端退出。 |
| `redrsi_serve/runtime/workspace.py` | 不同 · 两侧差异 | `69aae0bf26` → `afac05824e` | +76 / −143 | R 改写启动参数、快照与基线测量，安装只读观察扩展。保留 W 的初始源码、后端选项及校准协议。 |
| `redrsi_serve/sglang_hot_hook.py` | 不同 · W 差异 | `c556dc56a7` → `842e1da28f` | +0 / −7 | R 缺少 W 的昆仑解码图保护。保留原文件，物理重启路径避免原地重捕获。 |
| `redrsi_serve/skills_kb.py` | 不同 · R 变化 | `52d2aed8fb` → `ef89d7559b` | +16 / −1 | R 过滤历史负反馈并标注模式，影响可检索经验。保存原始条目，隔离不同协议的实验。 |
| `redrsi_serve/source_control.py` | 不同 · R 变化 | `5790ae6ae4` → `02031da006` | +76 / −0 | R 增加 Git 目录、环境、路径和独立对象库校验。可独立借鉴，注意 W 已有独立克隆函数。 |
| `redrsi_serve/vllm_entrypoint.py` | 不同 · 两侧差异 | `bf30f4ae63` → `0e2d270126` | +16 / −17 | R 将通用集体调用收窄到 ping，保留清缓存与分析控制。原生多引擎兼容函数在 B 已存在，需按功能拆分。 |
| `redrsi_serve/vllm_observer.py` | 仅 R · R 变化 | `—` → `0f0db5a516` | +77 / −0 | R 提供只读 worker 身份、模型模块与分析器卸载通道。可复用身份验证，不能替代符号调用计数或算子探针。 |
| `redrsi_serve/vllm_worker_extension.py` | 不同 · 两侧差异 | `a38ce6caaa` → `cd78b56517` | +14 / −134 | R 把在线观测移到独立文件，旧热方法仅供兼容。保留 W 的热路径、调用计数和恢复逻辑。 |
| `redrsi_serve/workflow_evolution.py` | 不同 · R 变化 | `51ba9f61a4` → `4aeda78ea8` | +25 / −42 | R 排除部分旧拒绝及中断，取消在线零调用禁用和相应裁撤条件。保留 W 的反馈规则。 |

### 引擎与脚本（21）

| 路径 | 状态与归因 | W → R 对象 ID | 增删行 | 实现影响与建议 |
|---|---|---|---|---|
| `engines/README.md` | 不同 · W 差异 | `b8c786c085` → `be1586c028` | +5 / −7 | W 增加后端矩阵及基础优化说明。保留现有引擎说明。 |
| `engines/README_zh.md` | 不同 · W 差异 | `bc1a9eab45` → `9a2fff4af2` | +5 / −7 | W 的中文后端矩阵和基础优化说明。保留。 |
| `engines/hotswap-runtime/kunlun-sglang-hotswap/README.md` | 仅 W · W 差异 | `1c73106513` → `—` | +0 / −44 | W 的 昆仑 P800 英文安装与使用说明。保留该后端。 |
| `engines/hotswap-runtime/kunlun-sglang-hotswap/README_zh.md` | 仅 W · W 差异 | `0e9749f0b7` → `—` | +0 / −44 | W 的 昆仑 P800 中文安装与使用说明。保留该后端。 |
| `engines/hotswap-runtime/kunlun-sglang-hotswap/hotswap_kunlun.patch` | 仅 W · W 差异 | `007f63594c` → `—` | +0 / −116 | W 的 昆仑 P800 昆仑 XPU 图及原生算子适配补丁。保留该后端。 |
| `engines/hotswap-runtime/kunlun-sglang-hotswap/install_hotswap_engine.sh` | 仅 W · W 差异 | `ac94231077` → `—` | +0 / −116 | W 的 昆仑 P800 独立工作区和引擎安装脚本。保留该后端。 |
| `engines/hotswap-runtime/kunlun-sglang-hotswap/launch_hotswap_server.sh` | 仅 W · W 差异 | `f05cbb19f6` → `—` | +0 / −75 | W 的 昆仑 P800 独立服务启动脚本。保留该后端。 |
| `engines/hotswap-runtime/ppu-sglang-hotswap/README.md` | 仅 W · W 差异 | `9bcc7ec5f5` → `—` | +0 / −47 | W 的 PPU-ZW810E 英文安装与使用说明。保留该后端。 |
| `engines/hotswap-runtime/ppu-sglang-hotswap/README_zh.md` | 仅 W · W 差异 | `022bfe5eca` → `—` | +0 / −47 | W 的 PPU-ZW810E 中文安装与使用说明。保留该后端。 |
| `engines/hotswap-runtime/ppu-sglang-hotswap/hotswap_ppu.patch` | 仅 W · W 差异 | `ea3d9e8ff2` → `—` | +0 / −103 | W 的 PPU-ZW810E PPU 运行时适配补丁。保留该后端。 |
| `engines/hotswap-runtime/ppu-sglang-hotswap/install_hotswap_engine.sh` | 仅 W · W 差异 | `8523403049` → `—` | +0 / −88 | W 的 PPU-ZW810E 独立工作区和引擎安装脚本。保留该后端。 |
| `engines/hotswap-runtime/ppu-sglang-hotswap/launch_hotswap_server.sh` | 仅 W · W 差异 | `35754da81e` → `—` | +0 / −34 | W 的 PPU-ZW810E 独立服务启动脚本。保留该后端。 |
| `engines/hotswap-runtime/sglang-hotswap/hotswap_sglang.patch` | 不同 · W 差异 | `ea3d9e8ff2` → `9596968875` | +5 / −36 | W 的 积压感知的预填充调度与贪心采样 优化在 R 的补丁中缺失。保留 W 发布材料，R 安装器不再应用运行时补丁。 |
| `engines/hotswap-runtime/sglang-hotswap/install_hotswap_engine.sh` | 不同 · 两侧差异 | `0b1400e913` → `97f1a9f990` | +20 / −54 | R 改用独立克隆并保留原生 SGLang 源码，W 还管理热适配及 Day-0。避免隐式更换基线。 |
| `engines/hotswap-runtime/sglang-hotswap/launch_hotswap_server.sh` | 不同 · R 变化 | `f675f69f3a` → `923cbf69f5` | +5 / −9 | R 独立启动 SGLang 时移除控制变量，禁用热钩子。该脚本不控制 RSI 调度。 |
| `engines/hotswap-runtime/vllm-ascend-hotswap/hotswap_vllm_ascend.patch` | 不同 · W 差异 | `526af3d64e` → `e88fd598a1` | +5 / −28 | W 的 纯文本调度和 MoE 分发 优化在 R 的补丁中缺失。保留 W 发布材料，R 安装器不再应用运行时补丁。 |
| `engines/hotswap-runtime/vllm-ascend-hotswap/install_hotswap_engine.sh` | 不同 · 两侧差异 | `a4ca43ee8e` → `7f29d70ef4` | +18 / −45 | R 改用独立克隆并保留原生 vLLM-Ascend 源码，W 还管理热适配及 Day-0。避免隐式更换基线。 |
| `engines/hotswap-runtime/vllm-ascend-hotswap/launch_hotswap_server.sh` | 不同 · R 变化 | `88c49065e8` → `efd0469cc8` | +6 / −13 | R 独立启动 vLLM-Ascend 时移除控制变量，直接启动原生 API 服务。该脚本不控制 RSI 调度。 |
| `engines/hotswap-runtime/vllm-hotswap/hotswap_vllm.patch` | 不同 · W 差异 | `1bb256520f` → `6b9235f500` | +4 / −24 | W 的 纯文本调度和采样 优化在 R 的补丁中缺失。保留 W 发布材料，R 安装器不再应用运行时补丁。 |
| `engines/hotswap-runtime/vllm-hotswap/install_hotswap_engine.sh` | 不同 · 两侧差异 | `ae7a4bcb94` → `393f9d054d` | +20 / −45 | R 改用独立克隆并保留原生 vLLM 源码，W 还管理热适配及 Day-0。避免隐式更换基线。 |
| `engines/hotswap-runtime/vllm-hotswap/launch_hotswap_server.sh` | 不同 · R 变化 | `e572aeeec6` → `b277ad47f6` | +6 / −13 | R 独立启动 vLLM 时移除控制变量，直接启动原生 API 服务。该脚本不控制 RSI 调度。 |

### 测试和专项检查（14）

| 路径 | 状态与归因 | W → R 对象 ID | 增删行 | 实现影响与建议 |
|---|---|---|---|---|
| `checks/test_cold_board_history.py` | 仅 R · R 变化 | `—` → `8a0fc12b82` | +433 / −0 | R 验证历史迁移、审计隔离、早停和生命周期计数。可用作解释差异的反例。 |
| `checks/test_cold_decisions.py` | 仅 R · R 变化 | `—` → `4689bf3317` | +236 / −0 | R 验证字段清理、指纹合并、Direct 复检与记忆过滤。相关行为不宜作为 W 等价标准。 |
| `checks/test_cold_only.py` | 仅 R · R 变化 | `—` → `65f847ac4e` | +399 / −0 | R 验证缓存、候选重启、完整负载、失败回滚及恢复。可参考事务和资源相关用例。 |
| `checks/test_cold_prompts.py` | 仅 R · R 变化 | `—` → `2246831a77` | +251 / −0 | R 验证提示、工具、修复和反馈中排除热更新信息。说明模型输入发生变化。 |
| `checks/test_cold_scheduling.py` | 仅 R · R 变化 | `—` → `b228ab914d` | +85 / −0 | R 验证独立老化和及时刷新 Profiler。与 W 的非空队列等待规则不同。 |
| `checks/test_git_isolation.py` | 仅 R · R 变化 | `—` → `55e7d35a01` | +176 / −0 | R 验证路径、Git 所有权、快照和提交隔离。可复用安全边界。 |
| `tests/test_base_optimizations.py` | 仅 W · W 差异 | `7927192c29` → `—` | +0 / −336 | W 覆盖 Day-0 补丁及适用条件。保留现有回归测试。 |
| `tests/test_bootstrap_resume.py` | 不同 · W 差异 | `a9d68cab72` → `e07b0a0349` | +1 / −28 | W 多检验安全回退时保留加载关键信息。保留。 |
| `tests/test_first_boot_timeout.py` | 仅 W · W 差异 | `3f498b144e` → `—` | +0 / −64 | W 覆盖设备有关的首次启动和重载超时。保留。 |
| `tests/test_kunlun_backend.py` | 仅 W · W 差异 | `986fe0b809` → `—` | +0 / −119 | W 覆盖昆仑平台及工具链。保留。 |
| `tests/test_llm_response.py` | 不同 · W 差异 | `09bb136cb2` → `4e627ee3d9` | +0 / −43 | W 多检验思考参数处理和请求重试。保留。 |
| `tests/test_opensource_and_bilingual.py` | 不同 · W 差异 | `8db07cc9e8` → `8cfe2c92b1` | +1 / −1 | W 的发布清单测试另覆盖 PPU 与昆仑。保留。 |
| `tests/test_ppu_backend.py` | 仅 W · W 差异 | `54fd91fb03` → `—` | +0 / −176 | W 覆盖 PPU 的环境、硬件与运行逻辑。保留。 |
| `tests/test_vllm_counter_and_fastprobe.py` | 仅 W · W 差异 | `46c85f3b18` → `—` | +0 / −84 | W 覆盖 vLLM 符号调用计数和探针时序。等价判断需要这些信号。 |

### 说明、知识与配置（7）

| 路径 | 状态与归因 | W → R 对象 ID | 增删行 | 实现影响与建议 |
|---|---|---|---|---|
| `.gitignore` | 不同 · R 变化 | `4fb237ec43` → `2ac24a1f88` | +2 / −0 | R 多排除工作目录及安装脚本产物。只涉及仓库卫生。 |
| `AGENTS.md` | 不同 · R 变化 | `4864ca3f9e` → `6d82ef8e68` | +15 / −2 | R 指定纯冷启动验证、预算和调度协议。与 W 的复现命令不同，不能当作等价性证据。 |
| `README.md` | 不同 · 两侧差异 | `a9403237da` → `0dce16fc1d` | +22 / −9 | R 描述纯冷启动操作，W 描述后续版本的硬件与基础优化。按最终实现分别维护。 |
| `README_zh.md` | 不同 · 两侧差异 | `f31d4fbf6e` → `9167830ee7` | +22 / −9 | 中文说明同步上述协议和版本差异。 |
| `references/hardware_backend_matrix.json` | 不同 · W 差异 | `4e61b6f122` → `714ffb4987` | +0 / −24 | W 多出昆仑和 PPU 的后端信息。保留设备映射。 |
| `skills/kunlun-p800/SKILL.md` | 仅 W · W 差异 | `b8de930cb3` → `—` | +0 / −36 | W 的昆仑平台调优知识。保留角色可用上下文。 |
| `skills/ppu-810e/SKILL.md` | 仅 W · W 差异 | `d222678c24` → `—` | +0 / −43 | W 的 PPU 平台调优知识。保留角色可用上下文。 |

## 完全相同的路径

以下 130 个路径的模式和内容在三个快照中都相同。调用方可能改变执行条件。

| 路径 | 共同对象 ID | 范围 |
|---|---|---|
| `.redrsi.env.example` | `369bf5ee49` | 配置示例。 |
| `LICENSE` | `852ee12ce3` | 许可证。 |
| `NOTICE` | `8e4e2d4e15` | 声明。 |
| `THIRD_PARTY_NOTICES.md` | `fec6b478dc` | 第三方声明。 |
| `assets/figures/fig_950dt_long_horizon.png` | `defe344f1c` | 静态图片。 |
| `assets/figures/fig_convergence_6scenarios.png` | `25556947a1` | 静态图片。 |
| `assets/figures/fig_hotswap_breakdown.png` | `d5bfa76dd7` | 静态图片。 |
| `assets/figures/fig_hotswap_runtime.png` | `fb227f644d` | 静态图片。 |
| `assets/figures/fig_system_architecture.png` | `f54fd8e871` | 静态图片。 |
| `assets/figures/fig_teaser_overview.png` | `97546f57a9` | 静态图片。 |
| `assets/figures/fig_workflow_meta_evolution.png` | `68fb79eb1e` | 静态图片。 |
| `assets/rednote_icon.png` | `8ce5cbc828` | 静态图片。 |
| `docs/ARCHITECTURE.md` | `8224bc4764` | 技术文档。 |
| `docs/RedRSI-Serve_Technical_Report.pdf` | `9d5310c348` | 技术文档。 |
| `docs/technical_report/README.md` | `1ef5370a8a` | 技术文档。 |
| `docs/technical_report/README_zh.md` | `114e3d643e` | 技术文档。 |
| `engines/hotswap-runtime/sglang-hotswap/README.md` | `fa73e8f0c6` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/hotswap-runtime/sglang-hotswap/README_zh.md` | `a0ef609333` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/hotswap-runtime/vllm-ascend-hotswap/README.md` | `41273e8bc8` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/hotswap-runtime/vllm-ascend-hotswap/README_zh.md` | `75f251005f` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/hotswap-runtime/vllm-hotswap/README.md` | `59e14ae61d` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/hotswap-runtime/vllm-hotswap/README_zh.md` | `15ee2ee3f7` | 热更新包的原说明。R 的安装与启动脚本已另行改动。 |
| `engines/releases/sglang-4xH20-Hy4-Flash/README.md` | `f7fc7e2623` | 发布场景的英文说明。 |
| `engines/releases/sglang-4xH20-Hy4-Flash/README_zh.md` | `25e259b95f` | 发布场景的中文说明。 |
| `engines/releases/sglang-4xH20-Hy4-Flash/engine.patch` | `7a00805edb` | 发布场景的引擎补丁。 |
| `engines/releases/sglang-4xH20-Hy4-Flash/install_engine.sh` | `d5197c4a32` | 发布场景的安装脚本。 |
| `engines/releases/sglang-4xH20-Hy4-Flash/start_server.sh` | `5677b8ee7a` | 发布场景的启动脚本。 |
| `engines/releases/sglang-8xGPU-HM-DS-V4.1/README.md` | `3c648902e5` | 发布场景的英文说明。 |
| `engines/releases/sglang-8xGPU-HM-DS-V4.1/README_zh.md` | `defb8cf062` | 发布场景的中文说明。 |
| `engines/releases/sglang-8xGPU-HM-DS-V4.1/engine.patch` | `b3ab3d6071` | 发布场景的引擎补丁。 |
| `engines/releases/sglang-8xGPU-HM-DS-V4.1/install_engine.sh` | `bd06a226da` | 发布场景的安装脚本。 |
| `engines/releases/sglang-8xGPU-HM-DS-V4.1/start_server.sh` | `6a645b926d` | 发布场景的启动脚本。 |
| `engines/releases/sglang-8xH20-DS-V4.1/README.md` | `2466e5b346` | 发布场景的英文说明。 |
| `engines/releases/sglang-8xH20-DS-V4.1/README_zh.md` | `d7158210b4` | 发布场景的中文说明。 |
| `engines/releases/sglang-8xH20-DS-V4.1/engine.patch` | `72d371f4ac` | 发布场景的引擎补丁。 |
| `engines/releases/sglang-8xH20-DS-V4.1/install_engine.sh` | `6c10f2aa3d` | 发布场景的安装脚本。 |
| `engines/releases/sglang-8xH20-DS-V4.1/start_server.sh` | `ba7008d371` | 发布场景的启动脚本。 |
| `engines/releases/sglang-8xH800-Qwen-27B/README.md` | `9ef3977ca5` | 发布场景的英文说明。 |
| `engines/releases/sglang-8xH800-Qwen-27B/README_zh.md` | `98dd188343` | 发布场景的中文说明。 |
| `engines/releases/sglang-8xH800-Qwen-27B/engine.patch` | `7a00805edb` | 发布场景的引擎补丁。 |
| `engines/releases/sglang-8xH800-Qwen-27B/install_engine.sh` | `2d3c46574a` | 发布场景的安装脚本。 |
| `engines/releases/sglang-8xH800-Qwen-27B/start_server.sh` | `0b5b70f692` | 发布场景的启动脚本。 |
| `engines/releases/sglang-8xH800-Qwen-Next/README.md` | `cbe8f65d4b` | 发布场景的英文说明。 |
| `engines/releases/sglang-8xH800-Qwen-Next/README_zh.md` | `8366eb84ae` | 发布场景的中文说明。 |
| `engines/releases/sglang-8xH800-Qwen-Next/engine.patch` | `7a00805edb` | 发布场景的引擎补丁。 |
| `engines/releases/sglang-8xH800-Qwen-Next/install_engine.sh` | `6b3efff1a0` | 发布场景的安装脚本。 |
| `engines/releases/sglang-8xH800-Qwen-Next/start_server.sh` | `220bda33cc` | 发布场景的启动脚本。 |
| `engines/releases/vllm-8xH800-Qwen-27B/README.md` | `3afd6c6f5c` | 发布场景的英文说明。 |
| `engines/releases/vllm-8xH800-Qwen-27B/README_zh.md` | `29bfad2546` | 发布场景的中文说明。 |
| `engines/releases/vllm-8xH800-Qwen-27B/engine.patch` | `d293fed046` | 发布场景的引擎补丁。 |
| `engines/releases/vllm-8xH800-Qwen-27B/install_engine.sh` | `eb244ff074` | 发布场景的安装脚本。 |
| `engines/releases/vllm-8xH800-Qwen-27B/start_server.sh` | `6071209ce3` | 发布场景的启动脚本。 |
| `engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README.md` | `42cbbf5285` | 发布场景的英文说明。 |
| `engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README_zh.md` | `c9ff084eba` | 发布场景的中文说明。 |
| `engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/engine.patch` | `c1d1582a16` | 发布场景的引擎补丁。 |
| `engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/install_engine.sh` | `90d1d31644` | 发布场景的安装脚本。 |
| `engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/start_server.sh` | `4ece5a7e20` | 发布场景的启动脚本。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md` | `486241aac9` | 发布场景的英文说明。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md` | `439a8ab16c` | 发布场景的中文说明。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/engine.patch` | `b9e19c7348` | 发布场景的引擎补丁。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/engine_prefill_tp2.patch` | `8b3a60a2b5` | 发布场景的预填充补丁。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/install_engine.sh` | `2abc3215a1` | 发布场景的安装脚本。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/prefix_stable_chat_template.jinja` | `4aa7c3a7cc` | 发布场景的聊天模板。 |
| `engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/start_server.sh` | `89a78d683f` | 发布场景的启动脚本。 |
| `engines/run_3way_ablation.py` | `f6f9e87f17` | 三路消融入口，独立于在线 RSI 评测。 |
| `engines/verify_lossless.py` | `ee2a27f13b` | 独立无损验证器，未改动。 |
| `examples/clusters.example.json` | `1a22cbad82` | 示例配置。 |
| `examples/multimodal_agent_spec.json` | `062556a89d` | 示例配置。 |
| `pyproject.toml` | `f788221e42` | 项目元数据与打包配置。 |
| `redrsi-serve` | `ca7e533782` | 命令行启动器，实际参数定义在 run.py。 |
| `redrsi_serve/__init__.py` | `a8dfae75dd` | 包入口。 |
| `redrsi_serve/agent_session_bench.py` | `be5317487c` | 多轮会话负载定义。 |
| `redrsi_serve/ast_digest.py` | `a103350fbb` | 源码语法树摘要。 |
| `redrsi_serve/async_benchmark.py` | `9509b56c7d` | 异步请求与基准统计。 |
| `redrsi_serve/compare.py` | `924de238e9` | 实验结果对比。 |
| `redrsi_serve/data/observatory.html` | `ef224e15bc` | Web 展示模板。 |
| `redrsi_serve/demo.py` | `169b2c8aa7` | 演示数据生成，与在线引擎启动无关。 |
| `redrsi_serve/diagnostics.py` | `a4cd14a7cc` | 诊断证据生成。 |
| `redrsi_serve/direct_goal.py` | `f5fd69be4f` | Direct 对照逻辑，公共调度和执行器另有差异。 |
| `redrsi_serve/fast_screen.py` | `cece363598` | ROI、微基准和拓扑辅助函数。实际筛选调用见 runtime/hotswap.py。 |
| `redrsi_serve/governance/__init__.py` | `b0d869db24` | 治理模块入口。 |
| `redrsi_serve/governance/contracts.py` | `3f733db886` | 请求与记录结构、指纹算法。输入在 R 中被提前清理。 |
| `redrsi_serve/launch_preflight.py` | `c057356cc1` | 原生配置预检。哪些请求会进入此处由调度器决定。 |
| `redrsi_serve/measurement.py` | `4b92575977` | 完整性检查。R 在更多阶段调用。 |
| `redrsi_serve/orchestration/__init__.py` | `0e1d95ddb4` | 编排模块导出。 |
| `redrsi_serve/outer_evolution.py` | `c26bec64f0` | 外循环轨迹分析。与在线 workflow_evolution.py 分开。 |
| `redrsi_serve/process_ownership.py` | `6d80bc0200` | 进程归属识别。启停时如何调用由 lifecycle.py 决定。 |
| `redrsi_serve/profile_trace.py` | `d8683590ed` | 分析器输出解析。 |
| `redrsi_serve/quality_retest.py` | `73b2ce58e9` | 独立任务质量验证。 |
| `redrsi_serve/reference_pack.py` | `93cfbc86ba` | 参考包读写与完整性检查。恢复时需明确指定原包。 |
| `redrsi_serve/runtime/evaluation.py` | `d1220d4549` | 数值校验、缓存清理和各负载测量。调用顺序及次数有差异。 |
| `redrsi_serve/runtime/profiling.py` | `7006f98693` | 运行时性能分析。触发时机和可用控制端点有差异。 |
| `redrsi_serve/scheduler_and_agents.py` | `2f1da49c23` | 兼容导出，具体调度和角色实现在 orchestration 下。 |
| `redrsi_serve/stagnation_doctor.py` | `06dde9aab9` | 搜索停滞诊断。 |
| `redrsi_serve/web_dashboard.py` | `248df68530` | 看板服务。 |
| `redrsi_serve/workload_observation.py` | `d436ef47b1` | 运行负载观测。 |
| `references/exploration_dimensions.json` | `146e817856` | 探索维度定义。 |
| `site/README.md` | `946aa730f2` | 网站材料。 |
| `site/app.js` | `72640bb908` | 网站材料。 |
| `site/data/live_runs.json` | `b3e334bc64` | 网站材料。 |
| `site/index.html` | `0263e0b05b` | 网站材料。 |
| `site/publish_run.py` | `8bad43cb56` | 网站材料。 |
| `site/styles.css` | `91cf5a4953` | 网站材料。 |
| `skills/ascend-950dt/SKILL.md` | `c61fee02f7` | 共享角色知识。 |
| `skills/batch-wave-and-slo-scheduling/SKILL.md` | `9d770b8261` | 共享角色知识。 |
| `skills/engine-kernel-acceleration/SKILL.md` | `f2eb5a2579` | 共享角色知识。 |
| `skills/parallel-topology-and-comm/SKILL.md` | `8707b7568a` | 共享角色知识。 |
| `skills/quant-moe-attention-backends/SKILL.md` | `bae3e122fd` | 共享角色知识。 |
| `skills/safe-kernel-and-source-patching/SKILL.md` | `29145789fe` | 共享角色知识。 |
| `tests/test_agent_session_bench.py` | `584d6e2a85` | 已有单元测试。 |
| `tests/test_async_benchmark.py` | `f40aa7f45b` | 已有单元测试。 |
| `tests/test_commit_transaction.py` | `b3ea135657` | 已有单元测试。 |
| `tests/test_concise_system.py` | `81f74d92d9` | 已有单元测试。 |
| `tests/test_diagnostics.py` | `fc1f9b1372` | 已有单元测试。 |
| `tests/test_direct_goal.py` | `17d2e06473` | 已有单元测试。 |
| `tests/test_doctor_and_repro.py` | `323af77ceb` | 已有单元测试。 |
| `tests/test_engine_internal_and_fasteval.py` | `0e8f6e1079` | 已有单元测试。 |
| `tests/test_engine_taxonomy.py` | `bc10fee4ce` | 已有单元测试。 |
| `tests/test_gpu_dispatch.py` | `38e24a05b5` | 已有单元测试。 |
| `tests/test_measurement.py` | `4ee2417e7d` | 已有单元测试。 |
| `tests/test_minimal_baseline_and_priors.py` | `bc39fa17c4` | 已有单元测试。 |
| `tests/test_native_environment.py` | `27a5e68917` | 已有单元测试。 |
| `tests/test_nested_workflow.py` | `f9ce27e33b` | 已有单元测试。 |
| `tests/test_operator_probe.py` | `e1fdca474e` | 已有单元测试。 |
| `tests/test_quality_retest.py` | `b4207b2037` | 已有单元测试。 |
| `tests/test_reference_pack.py` | `dbec0a3b3b` | 已有单元测试。 |
| `tests/test_reliability.py` | `3d171966cf` | 已有单元测试。 |
| `tests/test_self_evolving_fleet.py` | `0155cf6de1` | 已有单元测试。 |
| `tests/test_vllm_control.py` | `d529277d68` | 已有单元测试。 |
| `tests/test_workload_observation.py` | `13c944556e` | 已有单元测试。 |
