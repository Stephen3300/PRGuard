# PRGuard

PRGuard 是面向 Pull Request 的五角色代码评审对话系统。本目录包含 Streamlit 应用、本地 Qwen 基座与五个角色 Adapter、角色知识库、相似评论检索语料和环境配置模板。代码评审可以在本地运行；配置模板不包含部署地址、账号或令牌。

角色生成使用本地 Qwen 模型；Gemini API 是独立 Judge，负责检查候选评论并决定接受、定向修订、补查只读上下文或弃答。要得到 Judge 验证状态，需要配置 `GEMINI_API_KEY`；没有密钥或 API 失败时，候选仍保留，但标记为未验证，不回退到本地模型自评。会话保存在本机 SQLite。应用不会自动批准、合并或向 GitHub 写入评论。

## 启动

在 Windows 命令提示符（CMD）中从项目目录启动：

```cmd
cd /d C:\work\PRGuard
.venv\Scripts\python.exe -m streamlit run app.py
```

将示例路径替换成你的项目目录。

浏览器打开 Streamlit 显示的本机地址（默认 `http://localhost:8501`）。模型在首次发起评审时加载，第一次可能需要等待。项目用 `.env` 读取本目录下的模型、Adapter 和会话数据库路径；`.env.example` 是可移植的默认配置。

需要 NVIDIA GPU 和可运行当前 PyTorch/CUDA 环境的显卡驱动。角色声音由浏览器的 SpeechSynthesis 提供，实际声音取决于当前系统。

## 本地运行文件

- `app.py`、`src/prguard/`：聊天界面、对话记忆、角色编排、检索、模型路由和证据校验。
- `models/base/Qwen3-1.7B/`：本地开源基座模型。
- `outputs/adapters/by-role-selected/`：五个角色的证据感知 Adapter。
- `outputs/adapters/by-role/test_reviewer/`：测试/回归角色的旧版回退 Adapter。
- `data/knowledge/`：五个角色的专业知识库。
- `data/skills/`：按 role ID 加载的本地评审 Skills。
- `data/processed/train.jsonl`：运行时相似评论检索语料。
- `assets/avatars/*.svg`：运行时角色头像。
- `.venv/`：已安装的本地 Python 依赖。
- `.runtime/Python311/`：本项目虚拟环境使用的 Python 3.11 基础运行时。
- `outputs/conversations/`：首次使用时创建的 SQLite 对话历史。

训练用原始数据、其他训练检查点和日志，以及课程报告、PPT、开发说明和设计归档在同级 `PRGuard_过程材料` 中；它们不参与应用运行。

## Qwen2.5-Coder 快速角色微调验证

2026-12-29 的快速试验以 `Qwen/Qwen2.5-Coder-1.5B-Instruct` 为基座，为五个角色分别训练 NF4 QLoRA Adapter；每角色固定种子抽取 64 条、训练 8 steps，并按验证 loss 从 4 个检查点中选取。Held-out split 每角色抽 20 条做 token-loss smoke，Base → Adapter 分别为：Functional 2.0378→1.9295、Maintainability 1.6969→1.5890、Docs/API 1.8587→1.7577、Requirements 2.0745→1.9547、Test 1.9365→1.8440。该小样本结果只表示目标 token 拟合变化，不代表代码缺陷判断准确率；完整测试与语义评测仍待后续完成。模型权重和 Adapter 文件没有提交到 GitHub。

## Agent 编排、工具与记忆

- LangGraph 按 `prepare → main_router → mcp_context → long_term_memory → role_start → role_draft → deterministic_gate → Gemini Judge → role_finish` 执行。每轮由本地主 Router 按问题选择最多三个角色；输出限制在五个已知 role ID 内，无效输出时用保守规则回退。评测脚本仍可显式指定角色。
- 通过 JSON/证据硬门禁后，由 Google Gemini API 独立 Judge 检查角色范围、问题可信度、diff 支持和可执行性。Judge 可接受、要求修订、建议补查授权只读工具或弃答；它不能绕过确定性门禁，也不直接执行工具。
- Judge 不可用、超时或输出无效时，候选保留为未验证；系统不会回退到本地角色 Adapter 充当 Judge。每个角色最多修订 5 次。相同输入、回复、模型和 Judge Prompt 版本的判定会缓存；修订记录保留在会话元数据中，其他角色的既有结果不会因单个角色重试而被删除。
- 429/503 的 Judge 请求有界退避重试；批量评测可设最小请求间隔，缓存命中不计 API 请求。离线契约评测不调用 Google。
- 在线 Judge 对结构/证据门禁已通过的候选调用 Gemini，包括检查模型是否应当弃答；格式或证据硬门禁失败时先由确定性规则阻断并要求定向修正。Judge rubric 覆盖角色范围、问题可信度、变更支持、可执行性和置信度；低置信或关键分项不足不能自动通过。
- Judge 只给当前角色回修建议。LangGraph 保留每一版候选、Judge 结果和工具轨迹，最多修订 5 次；不会因为一个角色回修而清除其他角色已完成的意见。API 不可用时不消耗额外模型生成去自评。
- Gemini Judge 需要 `GEMINI_API_KEY`。请求会把本轮 Issue、diff、候选回复和必要的只读上下文发往 Google；免费层级可能使用提示和回复改进产品，公开/脱敏样本之外不要发送未获准外发的代码。
- MCP 服务提供 `inspect_diff`、`read_repository_file`、`search_repository` 三个只读工具。仓库根目录受 `.env` 中 `PRGUARD_ALLOWED_REPO_ROOTS` 限定；拒绝路径穿越、`.env`/密钥、隐藏/生成目录和大文件；没有 shell、文件写入或 GitHub 写入工具。每个角色的 ReAct 补查工具还受角色 allowlist 限制。
- 五份角色 Skill 文件从项目自有目录按 `role_id` 加载，作为检查流程和工具范围指引；目标仓库中的 Skill 不会被当作系统指令。
- Streamlit 的 Chat 页不要求用户选择角色，只显示用户和被路由角色的对话；Router 理由、角色人设、证据/Judge/工具轨迹及失败详情在“诊断与角色”页查看。
- 短期记忆使用 SQLite 会话历史和 LangGraph checkpoint；保留近期对话并压缩较早的用户要求与通过硬门禁的发现，未验证草稿不会进入后续角色上下文。
- 长期记忆按仓库路径隔离，只保存用户明确提交的约定、决策和技术事实；不作为当前 diff 证据。
- Reflexion 可由 UI 选择启用：只记录固定 lesson code、任务哈希和判定元数据，不保存 diff 或评论原文；同仓库同角色至少两项独立高置信经验才会作为低优先级、不可信提示被检索，记录 90 天过期且可在 UI 删除。它不能充当事实或 diff 证据。

## Agent 自动评测

在 CMD 项目目录运行：

```cmd
.venv\Scripts\python.exe scripts\evaluate_agent.py --probe-mcp
```

评测用临时合成仓库和确定性假模型，不加载 Qwen、不调用云 API、不需要人工标签。它检查 LangGraph 角色路由/检查点/删除、MCP 工具注册与作用域、短长期记忆保留和隔离、证据门禁，以及可选的 MCP 调用或安全回退。机器可读结果写入 `outputs/evaluations/agent_eval_latest.json`。

当前 OpenJudge 工程合约为 39/39；MCP SDK transport 实际走 MCP 模式且无本地回退。Reflexion 独立合约为 13/13。它们检查工程行为，不代表真实代码缺陷语义判断能力。

Gemini Judge 的上一轮结构化请求曾成功；本轮合成在线 smoke 遇到 `ConnectTimeout`，没有产生新的在线判定结果。key 只从本机 `.env` 读取，不打印。离线合同检查与显式确认后的 live synthetic smoke 命令：

```cmd
.venv\Scripts\python.exe scripts\smoke_gemini_judge_api.py --offline-contract
.venv\Scripts\python.exe scripts\smoke_gemini_judge_api.py --live --confirm-rotated-key --confirm-synthetic-data-send
```

真实请求前应在 AI Studio 轮换旧 key，并将新 key 写入被 Git 忽略的本机 .env。批量评测可设置 Judge 请求最小间隔；429/503 有界重试，超限后仍 fail-closed 为未验证。

快速 ReAct 集成检查在 5 条样本上无运行异常：4 条由 Gemini 选择弃答，1 条证据门禁达到修订上限。样本量只够确认流程接通；完整 50 条 ReAct 前后评测暂缓，避免把小样本当成性能指标。

该评测衡量 Agent 的工程契约，不衡量代码缺陷判断的语义精确率或召回率。CRC-PY 公开测试数据中的 reviewer comment 和 `line_number` 可用于参考评论/行锚点对齐代理指标；它们不是经过逐条语义核验的缺陷真值。现有模型测试中的行锚点匹配率不能称为语义准确率。

在独立的新 CRC-PY PR 上评估当前混合 Adapter 路由，并生成参考评论覆盖率样本：

```cmd
.venv\Scripts\python.exe scripts\evaluate_reference_issue_coverage.py --samples-per-role 10
```

历史 50 PR 的 Codex 覆盖初判是 Judge 接入前的代理结果。之后 Gemini 对保存的同批 50 条候选做了事后覆盖评测：**50/50 完成，34 次缓存命中、0 次 API 错误，Judge 将 50 条均判为未覆盖**。候选来自 ReAct 升级前，评测使用恢复出的单文件 diff hunk；这说明该批候选没有覆盖对应 reviewer comment，不等于真实缺陷准确率或召回率。

已保存候选通过 ReAct 的 dry-run 确认 50/50 可复用；Judge 接受时不会再调用 Qwen，只有要求修订时才重新生成。该回放入口用于后续完成同批样本的 ReAct 配对评测。

### Judge 回放与检索代理评测

在 CMD 项目目录中，可对已有输出进行小批量 Gemini Judge 影子评测：

```cmd
.venv\Scripts\python.exe scripts\evaluate_saved_outputs_with_gemini_judge.py --input "完整的公开预测JSON路径" --limit 10 --allow-public-or-sanitized-content
```

若输入预测没有保存 diff，可用 `--raw-test "CRC-PY的公开test.json路径"` 按 repo/PR/文件/行号还原样本上下文。脚本绝不把 `human_reference_comment` 放进 Judge 请求。重复请求使用 SQLite 缓存；结果属于 LLM 判读代理，不是金标准。

如需评估“模型生成的诊断是否覆盖公开数据集中原 reviewer comment 指出的问题”，可在生成完成后单独运行覆盖评测。该脚本直接读取已保存预测，不重跑 Qwen；参考评论只进入事后 Gemini Judge，不会进入候选生成上下文：

```cmd
.venv\Scripts\python.exe scripts\evaluate_reference_coverage_with_gemini.py --input "已保存的50条预测.json" --raw-test "CRC-PY的公开test.json" --limit 50 --dry-run
.venv\Scripts\python.exe scripts\evaluate_reference_coverage_with_gemini.py --input "已保存的50条预测.json" --raw-test "CRC-PY的公开test.json" --limit 50 --allow-public-or-sanitized-content
```

先用 `--dry-run` 检查候选、参考评论和 diff 是否齐全；第二条命令才会发起 Google API 请求。输出分为完全、部分、未覆盖和不可判定，并按全部样本与可判定样本分别计算覆盖比例及角色分项。CRC-PY reviewer comment 不是经核实的缺陷真值，因此这些结果称为“参考评论覆盖代理”，不能称为语义准确率、缺陷召回率或真实缺陷检出率。运行会把公开样本中的 diff、候选和参考评论发送给 Google；免费层级可能将提示和回复用于改进产品。

运行 BM25 与原词项重合检索的弱标签对照：

```cmd
.venv\Scripts\python.exe scripts\evaluate_retrieval_proxies.py --train "train.jsonl路径" --test "test.jsonl路径"
```

基于 CRC-PY evidence-aware split 的 5,412 条训练记录与 696 条测试记录，只有 15 个可用于精确重复评论对照的正例。Top-5 的 overlap Hit@5/Recall@5/MRR@5 为 40.0%/17.4%/0.367，BM25 为 53.3%/25.8%/0.444，因此默认排序改为 BM25。该弱代理只衡量精确规范化评论重复，不能代表语义相关性或真实缺陷召回率。

检索层还实现了本地 dense 与 BM25+dense RRF hybrid 可选模式。通过 PRGUARD_RETRIEVAL_RANKER 选择 overlap/bm25/dense/hybrid；dense/hybrid 需要预先下载到本地的 Transformers encoder，并通过 PRGUARD_EMBEDDING_MODEL 指定目录，运行代码不会自动联网下载。PRGUARD_EMBEDDING_DEVICE 默认为 cpu，避免与模型推理争抢显存。本轮没有配置 embedding 权重，dense/hybrid 尚未测得效果；在线稀疏检索默认使用 BM25。

若已有本地编码器权重，可在 CMD 对照：

```cmd
.venv\Scripts\python.exe scripts\evaluate_retrieval_proxies.py --rankers overlap bm25 dense hybrid --embedding-model "本地编码器模型目录"
```

### 腾讯朱雀 A.I.G

`scripts/run_aig_mcp_scan.py` 可将有限的 MCP/Agent 源文件上传到用户本机 A.I.G 服务执行 MCP 扫描；默认只允许 loopback 地址，并要求显式传 `--confirm-source-upload`。它不会上传 `.env`、模型、原始数据或训练产物。A.I.G 服务需要单独启动；项目没有随附实际扫描结果。

腾讯 A.I.G MCP 扫描入口已实现，但服务未启动，本项目尚无实际 A.I.G 扫描结果；正式扫描前要确认服务状态及待上传源文件范围。通用 [Claw-Eval](https://github.com/claw-eval/claw-eval) 不是阿里项目，它评测跨任务 Agent 能力，不能替代 PR 代码评审覆盖评测。阿里对应的 [skill-up](https://github.com/alibaba/skill-up) 面向 Agent Skills/Workspace 评测；当前机器没有它要求的 Go 1.26，因此尚未运行 CLI。项目使用 OpenJudge 检查本地角色 Skills 与工程契约，Gemini 负责运行时质量判断与事后参考评论覆盖评测。

脚本排除历史配对 PR 和训练 repo+PR，每个角色抽 10 条；测试角色走 legacy Adapter，其余角色走 selected Adapter。公开记录不含完整仓库快照，所以此评测禁用 MCP 仓库检索，长期记忆为空。

### 从已保存候选续跑 ReAct

之前的 candidate JSON 可以作为图流程首稿；Gemini 直接评审该首稿，只在明确要求修订时才重新调用 Qwen。参考评论仅作为输出后的评测字段，不进入运行时 Judge 或生成上下文。

先 dry-run 检查可复用数量：

```cmd
.venv\Scripts\python.exe scripts\replay_saved_candidates_through_react.py --input "saved_predictions.json" --raw-test "CRC-PY test.json" --limit 50 --dry-run
```

完整 50 条实时评测仍需要新 key、GPU 和配额；推荐先确认 API 间隔与单样本结果，再执行整批。

## Git 说明

模型、Adapter、虚拟环境、随项目打包的 Python 运行时、原始/处理数据、日志和 SQLite 数据库由 `.gitignore` 排除，所以提交源码仓库时不会上传这些大文件。GitHub 克隆仓库后需要自行安装环境、下载模型和数据并训练/恢复 Adapter；本地这个运行目录已经包含所需文件。运行还需要本机 NVIDIA 驱动以及浏览器/操作系统提供的语音合成能力。
