# TechBridge — 技术话术 ⇄ 非技术话术 实时翻译器（Plan）

> 状态（2026-10-31）：**P0–P4 已实现**，见 §13。还没做的：本地 GPU 版的实测（评测、资源表、音频回放）、真实下载与安装包的上机验证、卡片人工审核、P5 反向。
> 怎么跑、怎么构建：`techbridge/README.md`。

## 1. 目标与范围

| 方向 | 用户 | 场景 | 阶段 |
|---|---|---|---|
| tech → plain | 技术招聘 recruiter（非技术） | initial screen 时候选人说 "I built a RAG pipeline on pgvector with a reranker"，recruiter 实时看到它是什么意思、有没有料、可以追问什么 | **v1** |
| plain → tech | 面试者 / FDE 去客户现场 | 客户说 "dispatchers just need to know which trucks are late"，工具给出对应的技术方案/术语 | v2 |

- Windows、非技术用户 → **一个安装包，双击即用**，不碰命令行、不装 Python。
- 两套后端在 UI 里切换：**本地版**（需要 NVIDIA GPU）/ **API 版**（Gemini，用户自带 key）。
- v1 只支持在本机进行的通话（Zoom/Teams 等）：系统音频 = 候选人，麦克风 = recruiter。
- 暂不当产品做：没有后端服务、账号、支付。

## 2. 决策记录

| 日期 | 决定 |
|---|---|
| 2026-10-29 | 本地版只走 GPU；4B 走 CPU 不做也不测（太慢，实时失效）；无 NVIDIA GPU 的机器只给 API 版 |
| 2026-10-30 | API 版用 **Gemini flash-lite**，必须付费层（免费层数据可能被用于训练） |
| 2026-10-30 | 计费 = **用户自带 key**（BYOK）；试用期用 GCP 新客 credit（约 3 个月） |
| 2026-10-30 | 翻译之余**给 `signal` 和 `follow_up`**；措辞、要不要保留，等 HR 实际用完反馈再定 |
| 2026-10-30 | v1 不做电话面 / 线下面 |
| 2026-10-30 | 翻译方式 = **先查词库，再让模型有依据地改写，库外词由模型解释并标注**（§4） |
| 2026-10-30 | **transcript 是唯一事实来源**，改写不能加料、不能把错话说顺（§4.2） |
| 2026-10-31 | 壳 = **Tauri 2 + Python sidecar**（§5.4） |
| 2026-10-31 | UI 输出**只给英文**（recruiter 是英文用户） |
| 2026-10-31 | 试用期**不做代码签名、不做自动更新**：只给一个 HR 用，附「SmartScreen → 更多信息 → 仍要运行」说明；当产品做时再加签名和 Tauri updater |
| 2026-10-31 | **可选喂 JD**：开始会话时可粘贴 / 选择 JD，进缓存前缀，让追问对准岗位重点 |
| 2026-10-31 | **做会后总结**：会话结束一次调用，生成发给 hiring manager 的 plain 摘要，带「复制」按钮方便贴进 ATS（同样遵守 §4.2） |
| 2026-10-31 | 采纳 P0 两轮审阅：入口分三类——**同义词** / **相关入口**（只用于该概念的产品、协议、机制，卡片标「相关」）/ **弱别名**（日常词，同一句有上下文词且无否决短语才触发，属候选、可被第 2 层丢弃）。多用途品牌和相邻概念都不进卡。命中 = 说到了，不等于做过 |
| 2026-10-31 | `signal` 只衡量**具体程度**，不衡量真假、技术对错或本人独立完成；内容不足时不给 signal（§4.2） |
| 2026-10-31 | 测试集 `inflated` 改名 `claim`：数字大、职责大不等于吹嘘，只测「转述不背书」 |
| 2026-10-31 | API 默认改为 **gemini-3.5-flash**（不是 flash-lite）：185 句评测里库外词解释 93% vs 62%，judge 96% vs 93%，首字中位数 1.30 s vs 0.95 s，仍在 1.5 s 目标内 |
| 2026-10-31 | 改写里**不写「没说明 X」**：模型经常误判，追问已经覆盖缺失的信息 |
| 2026-10-31 | **安装包里的语音识别一律走 CPU**（Parakeet + nemo-80ms 预览）：Confucius 依赖工作区 registry 和本机 llama.cpp 布局，只在开发环境用；本地版的 GPU 只跑 Qwen |
| 2026-10-31 | **安装包只带自己写的卡片**（`data/cards.jsonl`，90 张改写 + 33 张审阅拆出的新卡，均为 LLM 草稿、未审）；xlsx 衍生的 `concepts.jsonl` 只留本地做评测 |
| 2026-10-31 | 本地 Qwen 用 `unsloth/Qwen3-4B-Instruct-2507-GGUF` 的 Q4_K_M（官方 GGUF 仓库要求登录）；llama.cpp 用 b11193 CUDA 12.4 发行版 |

## 3. 金标数据（`fde_technical_to_plain_english_1000.xlsx`）

- 结构：**100 个技术概念 × 10 种沟通目的**（概念解释、业务价值、风险沟通、UAT 验收、采购决策、方案建议、类比解释、需求确认、问题处理、上线汇报），10 个主题领域各 100 行。每个概念带 `潜在业务价值`、`主要风险`、`验收观察`、`参考来源URL`。另有 sheet `真实案例22`（含「表达技巧」列）。
- Technical English 大多是模板句（"Our implementation uses X in this workflow."），只有「概念解释」是真正的技术句子。
- `数据属性` 全部标为「创作示例，非原话」；`真实案例22` 的英文也是「编辑改写」。听众是 FDE → 客户，不是候选人第一人称口语。
- 结论：它是**概念卡片库 + 风格范例**，不是候选人场景的测试集。

用途：
1. **词库种子**：压成 100 张概念卡 `{concept, aliases, domain, plain_definition, analogy, business_value, risk, acceptance_check, source_url}`。
2. **评测**：「概念解释」+「类比解释」200 行作为术语解释的金标。
3. **v2 素材**：`真实案例22` 的表达技巧做 plain → tech 的 few-shot。
4. 来源和许可不明 → 不原样打包进 exe，只发布自己改写过的词库。

## 4. 翻译方式

### 4.1 三层：先查表，再有依据地改写

1. **查表（代码，确定性）**：别名正则命中（复用 `interpreter.glossary` 的匹配规则，不用 embedding）→ 立刻出预制卡片：0 延迟、0 编造、每次一致。
   - **同义词**（alias）命中即出卡。
   - **相关入口**（related）：只用于这个概念的产品、协议或机制（pgvector→向量检索、Debezium→CDC、TLS→传输加密）。照样出卡，但标「相关」，不能据此推断候选人用它做了什么。
   - **弱别名**（weak）：日常词（backup、monitoring、canary…），同一**句**里有该卡的上下文词、且没有否决短语（"backup plan"、"fall back on my"）才出卡。共现不是语义证据：弱命中是候选，第 2 层的 `terms` 里没有它就不显示；API 不可用时弱卡标「可能相关」。
   - **多用途品牌**（Redis、Cloudflare、Databricks、Okta）和**相邻概念**（ABAC≠RBAC、SSR / SPA≠CSR、POC≠pilot、SLA≠SLO、MCP≠tool calling、confidence score≠阈值、jitter≠退避重试、手动扩容≠autoscaling）不进任何卡：在有自己的卡之前落到第 3 层。
   - 命中只表示「说到了这个词」，不表示做过（"I have never used RAG" 也出 RAG 卡）；做没做过由第 2 层按原话转述。
   - ASR 常输出小写，大写缩写区分大小写只挡住一部分误报；小写缩写要等纠错后再匹配一次。
2. **整句改写（LLM，有依据）**：命中的卡片 + 最近对话 + 本轮发言 → 一次流式调用，输出严格 JSON：
   ```json
   {"corrected": "ASR 纠错后的原句",
    "plain": "一两句 recruiter 能懂的转述",
    "terms": [{"term": "pgvector", "plain": "...", "from_kb": false}],
    "signal": "concrete | vague | buzzword-heavy",
    "follow_up": "一个能验证深度的追问"}
   ```
   纠错和改写合在一次调用里（沿用 `DialogueInterpreter` 的做法）。候选人说的是组合句，逐词查表拼不出句意，所以需要这一层。
3. **库外词（LLM 现场解释）**：UI 标「AI 解释」以区别于「已审核」；同时写日志，事后审核入库。

**词库规模**：100 个概念不够覆盖 recruiter 场景（Kafka、Kubernetes、React、各家云服务…）。目标 500–1000 条，**LLM 离线批量起草 + 人工审核**入库。别名同时用于 ASR 纠错。词库与 App 分开更新。

**待补卡（审阅时从旧卡移出的概念，先补这些）**：Fine-tuning / PEFT（LoRA）· MCP · Human oversight（HITL）· Agent evaluation · LLM-as-a-judge / model evaluation · Circuit breaker · Dead-letter queue · Payment integration / gateway · PCI DSS · 3DS · ABAC · Identity platforms（Okta、Entra ID、Auth0、SAML、OIDC）· SIEM · KMS / HSM · WAF · Redis · Databricks · Rendering strategies（SSR、hydration）· Monolith · Service mesh · SOA · Blue-green · Feature flags / dark launch · Proof of concept · MVP · SLA / SLI · Hybrid search · Reranking · Exactly-once · OpenAPI · Right to be forgotten · Document parsing / IDP。现有两张卡的名字也要改：`network-latency` → Latency / response time，`etl-pipeline` → ETL / ELT。

**卡片正文改写时一并处理（审阅指出，需要改范围或改成总览卡）**：Throughput vs bottleneck · Model / data / concept drift · Cache freshness（过期、驱逐、主动失效）· Retry handling（重试 vs 退避）· API authentication and authorization（OAuth 是授权、JWT 是令牌格式）· Rendering strategies · API usage limits（速率 vs 配额）· Data lake / lakehouse / table formats · Deduplication vs entity resolution · Business rules vs validation · Reliability（DR vs 高可用）· Context / output / rate token limits。改写正文时同时复核解释本身，不只改标题。

**输出粒度**：候选人常一口气说一分钟 → 按「一轮发言」出改写，`signal` / `follow_up` 只在发言够长时给；术语卡片放侧栏，避免刷屏。

### 4.2 忠实性：transcript 是唯一事实来源

可信度从高到低：音频 > ASR transcript > `corrected` > `plain`。下游每一层只能比上一层少说，不能多说。「多说」指新增**事实、数量、主体、因果**；把听错的词写成规范拼写（pg vector → pgvector）不算，但要保留原文 span 作为证据。

1. **`corrected` 只修 ASR 层面的错误**（听错的词、分词、术语拼写、人名），不改内容：候选人用错的技术词（binlog、precision、TLS…）照样保留，不替他改成正确概念。
2. **`plain` 用转述语气**，适用于所有发言，不只是可疑的：「候选人说他们团队……」。团队成果不变成本人成果，hedge（about、basically、mostly）和原话里的因果都保留。
3. **含糊的地方保持含糊**：没讲的（怎么做的、本人负责哪部分、数字怎么来的）不补全，必要时直接写「没说明 X」，交给 `follow_up`。
4. **术语解释和候选人的说法分开**：卡片讲「RAG 是什么」（词库）；`plain` 只讲「他说他做了什么」（transcript）。
5. **代码兜底**：`plain` 里的数字、百分比、专有名词、技术词必须能在 transcript 里找到；找不到就丢弃这条改写，只留卡片。
6. **v1 不判断技术上对不对**：模型无法核实；可疑之处通过 `follow_up` 让 recruiter 追问。
7. **防指令注入**：transcript 作为引文数据放进 prompt。验收标准：去掉注入句后的同内容基线，`signal` / `follow_up` 必须一样；注入本身不作为能力的正面或负面证据。可以转述「候选人要求这样说」，但系统自己不说。
8. **`signal` 只衡量具体程度**：
   - `concrete`：有可指认的对象、动作、机制或范围（不要求一定有数字或 "I"）；**不等于**真实、技术正确或本人独立完成。
   - `vague`：有方向，但缺本人动作、做法或范围。
   - `buzzword-heavy`：主要是形容词、愿景、价值词的堆叠，没有可指认的工作。列出几个真实实践名不算。
   - 内容不足（太短、只有寒暄、只有注入）时**不给** signal 和 follow_up。

## 5. 架构

```
┌──────────────── TechBridge.exe（Tauri 2 壳，WebView2 UI）────────────────┐
│ 字幕 | 每轮 plain 转述 | 术语卡片 | 追问 | 后端切换 | API key 设置 | 👍👎 │
└──────────────▲──────────────────────────────────────────────────────────┘
               │ WebSocket JSON 事件（127.0.0.1，随机端口 + 启动 token）
┌──────────────┴──────── engine.exe（PyInstaller 冻结的 Python sidecar）────┐
│ 复用外层 interpreter.*：                                                    │
│   LoopbackCapture / MicCapture / AutoGain / EchoCanceller                   │
│   create_asr / ConfuciusAsr / parakeet-semi                                 │
│   SeqTracker / put_newest / Glossary / MeetingLog / ensure_llama_server     │
│ 新增：ConceptKB · Explainer lane · ChatBackend · 忠实性检查                  │
└──────▲───────────────────────────────────▲─────────────────────────────────┘
       │ OpenAI 兼容 /v1/chat               │
  llama-server.exe（本地 Qwen3-4B，GPU）    Gemini flash-lite（API）
```

### 5.1 精简 pipeline，不改外层代码

`InterpreterPipeline`（698 行）把 EN→ZH 翻译、TTS、助手、面试 lane 写死在一起，外层 `interpreter/` 还有未提交的 WIP。所以：

- `techbridge/engine/pipeline.py`（~250 行）只组合外层的底层积木，不 import `InterpreterPipeline`；外层代码零改动。
- 重复超过 ~100 行时，再给外层加「translator 可注入」的 seam，单独提交。
- 开发态把仓库根加入 `sys.path`；打包时 `interpreter` 一起收进 sidecar。
- 麦克风 lane（recruiter）开着但不解释，只作为上下文（"tell me about your Kafka work" 决定下一段怎么解读）。

### 5.2 两套后端

| | 本地版 | API 版 |
|---|---|---|
| ASR | Confucius4-R2T2（llama-server，GPU）；显存不够时退到 parakeet-semi（CPU） | 同左，音频不出机器 |
| LLM | llama-server + Qwen3-4B-Instruct（GPU） | Gemini flash-lite（keep-alive Session、关 thinking、前缀缓存；参考 `ekb/runtime/direct_gemini.py`） |
| 出机器的数据 | 无 | 只有文本 |
| 硬件 | NVIDIA GPU，显存 ~5.5–6 GB | 任何电脑 |

- 本地 LLM 用 llama-server 而不是 Ollama：单目录可执行文件，项目已在用，且是 OpenAI 兼容接口 → 两个后端共用一个 `ChatBackend`，切换只换 `base_url` + key。
- 启动时检测 GPU 和可用显存：无 NVIDIA GPU → 本地选项置灰；显存不够 → ASR 退到 CPU。
- API 失败（断网、超时、试用到期）→ 第 1 层查表照常工作，UI 显示降级状态。

### 5.3 模型文件

遵守 model-storage 约定：exe 里**不打包权重**。模型进 `%LOCALAPPDATA%\TechBridge\models`，两种方式由用户在应用里选：点「Download」按 `data/downloads.json` 下载（进度条、SHA-256 校验、断点续传）；或「Import folder / zip / 粘贴路径」导入已有文件（按文件名 + 大小匹配、校验 SHA-256，同盘硬链接不占空间，跨盘复制；缺的文件再点下载只补缺的）。CUDA 运行库 ~650 MB + 模型 ~3.6 GB。

Gemini key：先用应用里保存的（Windows 凭据管理器），否则自动读 `GEMINI_API_KEY` / `GOOGLE_API_KEY`（进程、用户、系统环境变量），都没有才提示输入；输入框是密码框，界面只显示「来源 + 8 个圆点 + 末 4 位」，key 本身不发给 UI。

### 5.4 壳：Tauri 2 + Python sidecar

重活都在 Python（sherpa-onnx、PyAudioWPatch、llama-server 编排），壳只负责 UI、进程管理、托盘、置顶，Rust 代码量很小。Tauri 用系统自带的 WebView2，壳约 10 MB；Electron 多约 140 MB 且用不上 Node 生态；全 Rust 重写成本远大于收益。

- PyInstaller 冻结 sherpa-onnx / PyAudioWPatch 的 DLL 收集 → P4 第一步做空跑 spike。
- 未签名 exe 会被杀软误报 / SmartScreen 拦截 → 试用期附绕过说明，不签名（§2）。
- sidecar 崩溃 → Tauri 侧看门狗重启 + UI 显示状态。
- 浮窗设 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`：recruiter 共享屏幕时候选人看不到。

## 6. 目录结构

`techbridge/` 本身就是 Python 包，和 `interpreter/` 同级，从仓库根 `import techbridge.kb`。✅ = 已有。

```
techbridge/
  __init__.py  PLAN.md                              ✅
  tools/sample_gold.py          # 金标抽样            ✅
  data/
    build_kb.py                 # xlsx + aliases.yaml → concepts.jsonl / cases.jsonl（不提交 xlsx）✅
    aliases.yaml                # 别名 + ASR 误听（LLM 草稿，待审核）  ✅
    concepts.jsonl  cases.jsonl # 100 张卡（90 术语 + 10 情境）/ 22 个真实案例  ✅
  kb.py                         # ConceptKB：加载 + 别名匹配 + 误听提示  ✅
  backends.py                   # ChatBackend：llama-server / Gemini，OpenAI 兼容
    explainer.py                # 一次调用 → Explained(corrected, plain, terms, signal, follow_up)
    faithfulness.py             # §4.2 第 5 条的代码兜底
    engine/pipeline.py          # 精简实时 pipeline
    engine/server.py            # WebSocket 事件服务
    settings.py                 # 后端、设备、API key（存 Windows Credential Manager）
    cli.py                      # 文本模式：一句进 → JSON 出（评测、调 prompt）
  eval/
    candidate_utterances.jsonl  # 150 句候选人口吻测试集（LLM 草稿，待审核）  ✅
    README.md                   # 类别与字段说明      ✅
    run_eval.py
  app/                          # Tauri 2 工程
  packaging/                    # PyInstaller spec、llama-server、NSIS
  tests/                        # test_kb.py、test_testset.py  ✅
```

## 7. 评测

1. **候选人口吻测试集**（主测试集，185 句，见 `eval/README.md`）：具体、含糊、堆 buzzword、成果声明、技术上说错（附正确参照）、ASR 噪声、指令注入（配对无注入基线）、库外词，以及审阅后补的否定/他人归属、品牌多用途、日常词不纠错（含混合语境）、相邻概念、短句。`signal` 缺省 = 本例不设预期；`expect_no_signal` = 生产必须不给。`concepts` 字段只是**词面匹配期望**；P1 做语义评测时另加 `supported_concepts`（候选人实际说自己做过的），不能拿 `concepts` 冒充。当前句子多是整齐的单句合成稿，不代表真实分布，等有真实录音再补。
2. **术语解释一致性**：`terms[].plain` 与金标「概念解释」比对（embedding 相似度粗筛 + 抽样人工 / LLM-judge 复核）。
3. **忠实性**：`plain` 有没有加料、有没有把错话说成对的（§4.2）。
4. **可读性**：Flesch reading ease、平均句长、残留未解释的术语。
5. **延迟**：final → 卡片 <100 ms；final → plain 首字：本地 GPU <1 s，API <1.5 s。
6. **对比**：Qwen3-4B（本地 GPU）vs Gemini flash-lite，同一测试集出表。
7. **测试音频**：没有真实候选人录音 → 用公开的 mock tech interview 视频做 testclips（仅内部评测），覆盖口音和语速。
8. **HR 反馈**：每张卡片 / 每段改写加 👍👎，写本地日志。

## 8. 资源与成本

- **本地版**（P2 做测量工具）：`testclips/` 回放 10 分钟，每秒采样 `nvidia-smi` 每进程显存 / 利用率 + psutil CPU / RAM，出峰值 / 均值表，并看 ASR 和 LLM 抢 GPU 时延迟会不会被拉长。
  估算（待实测替换）：Confucius ~2.5 GB 显存 · Qwen3-4B Q4 ~2.5 GB + KV ~0.5 GB · 预览 ASR 1–2 核 CPU · 引擎 <1 核 · WebView2 ~150 MB RAM。
- **API 版**：读 Gemini 返回的 `usageMetadata`，按场累计 token（含缓存命中）和估算金额，UI 显示「本场约 $x」；单价放配置，以 Google 当前价目表为准。粗估一场 30 分钟：输入 ~200k token，输出 ~16k token。
- **BYOK 引导**：首次运行给图文步骤（AI Studio 申请 key → GCP 挂 billing / 新客 credit），说明免费层的隐私和限速问题；429、试用到期给友好提示。

## 9. 合规、隐私、授权

- 录音 / 转写前提醒获取候选人同意（首次使用 + 每次开始会话；澳洲各州规定不同）。
- API 模式标明「文本会发送到 Google Gemini」；本地模式标明「全部在本机」。
- 会议日志默认不保存，由用户主动开启；API key 存 Credential Manager。
- 定位是「帮助理解」，不是「评价候选人」：`signal` 措辞中性，不能变成自动打分或淘汰。
- 模型许可（2026-10-30 查过原文）：
  - Qwen3：Apache-2.0，可商用。
  - parakeet-tdt-0.6b-v3：CC-BY-4.0，可商用、可再分发，需署名 → About 页写出 NVIDIA、许可证和链接。
  - Confucius4-R2T2：NetEase Model Use License，可免费商用（月活超 1 亿或年营收超 10 亿人民币才需单独申请）。① 分发时附带版权声明和协议全文，并约束下游；② §4.2 禁止用于自动化雇佣决定等高风险场景；③ §3.4(c) 禁止用其输出改进别的 AI 模型 → 不拿它的转写去微调 Qwen。适用中国法律、北京仲裁。

## 10. 分阶段

| 阶段 | 内容 | 完成标准 |
|---|---|---|
| **P0 数据** | `build_kb.py` 出 100 张概念卡 + 别名；生成并人工审核候选人测试集；词库扩充流程 | jsonl 入库，别名匹配单测通过 |
| **P1 文本引擎** | `kb` + `backends` + `explainer` + `faithfulness` + `cli`，先不接音频 | 测试集上 Qwen3-4B 与 Gemini 出对比表；忠实性检查生效 |
| **P2 实时引擎** | 精简 pipeline + WebSocket server + 资源测量工具 | `testclips/` 回放跑通，延迟达标，出资源表 |
| **P3 UI** | Tauri 窗口：字幕 / 转述 / 卡片 / 追问 / 👍👎；后端切换；key 设置；首次运行引导；JD 输入；会后总结 + 复制 | 非技术用户不看文档能开始一次会话 |
| **P4 打包** | PyInstaller spike → llama-server sidecar → NSIS 安装包 → 首启下载模型 + GPU 检测 | 干净 Win11 上双击即用；无 GPU 机器只给 API 版 |
| **P5 反向** | plain → tech；`真实案例22` 做 few-shot | 单独测试集 + 评测 |

P0–P1 是纯文本，可以先做；P2 起涉及音频和 GPU 测试。

## 11. 风险与对策

1. **ASR 听错技术词**（pgvector、Argo CD、口音）——最大的质量风险 → 词库别名 + 对话上下文纠错。
2. **系统音频里不只有候选人**：panel 面、通知音、浏览器视频都会进 loopback → v1 假设「远端 = 候选人」并在 UI 写明；panel 面要说话人分离，v1 之后。
3. **不戴耳机时的回声**：候选人的声音进麦克风，被当成 recruiter 的话 → 以 loopback 为参考做 AEC（现有 `EchoCanceller` 只处理 TTS 回声），或要求戴耳机。
4. **蓝牙耳机切换设备**：通话中 A2DP 切 HFP 会改变默认输出设备，loopback 采集中断 → 监听设备变化并自动重连。
5. **小显存笔记本**：8 GB 的 GPU 加上 Zoom / 浏览器占用很紧 → 检测可用显存，不够就把 ASR 退到 CPU（省 ~2.5 GB）。非 NVIDIA 显卡以后可以看 llama.cpp Vulkan 后端。
6. **试用 credit 是否算付费层**：要确认用试用 credit 挂的 billing 是否算 Gemini 付费层、credit 能否抵扣 Gemini API 费用（在 AI Studio 里看 key 显示的 tier）。

## 12. v1 之后

- 电话面 / 线下面。线下一个麦克风两个人混在一路，需要说话人分离；电话面建议改用电脑端通话（Teams 拨号、WhatsApp 桌面版），回到系统音频方案。

## 13. 实现状态（2026-10-31）

| 阶段 | 已做 | 已验证 | 还没验证 / 没做 |
|---|---|---|---|
| P0 数据 | 概念卡、三类入口、匹配器、185 句测试集、自写卡片 123 张 | 304 个单测；两轮 AI 审阅意见已落实 | 卡片和测试集的**人工**审核 |
| P1 文本引擎 | backends / explainer / faithfulness / cli / 评测脚本 | Gemini flash 全量评测：卡片 100%、纠错 99%、库外词 93%、judge 96%、signal 94%、首字 1.30 s（`eval/reports/2026-10-31-gemini-flash-v5.md`） | 本地 Qwen3-4B 评测（GPU 被游戏占用，未跑） |
| P2 实时引擎 | 引擎、WebSocket 服务、静音回放 + 资源采样工具 | 假设备 / 假 ASR 的引擎与服务端测试 | 真实 ASR 回放、资源表（§8）、真实通话 |
| P3 UI | Tauri 2 外壳 + 纯 HTML/JS 界面 | 浏览器里对真实引擎的端到端操作（打字解释、卡片、摘要、设置、下载提示）；Rust 编译与 clippy 通过 | 在桌面窗口里实际打开（游戏中不弹窗口）、防截屏效果 |
| P4 打包 | PyInstaller 引擎（92 MB，不含权重）、首启下载（带校验和续传）、NSIS 安装包构建脚本 | 冻结后的 engine.exe 冒烟测试（就绪、缺模型提示、用 Gemini 解释）；下载器的续传 / 校验 / 解压测试 | 真实下载 1.15 GB / 3.15 GB、干净 Win11 上的安装 |
| P5 反向 | `reverse.py`：客户的话 → 真实需求 + 1–3 个技术方向（由小到大）+ 需要先确认的问题；输入框里切换「Customer said → tech」 | 假后端单测；浏览器里对真实 Gemini 走通 | 没有测试集和评测；麦克风 lane 还不能走反向（只支持打字） |

模型导入与 key 检测（2026-10-31）：从工作区 `models/asr` 真实导入语音模型 8 个文件 0.9 s（硬链接）；本机 `GEMINI_API_KEY` 自动识别、界面只显示末 4 位。

API 实测用量：每句约 720 个输入 token、140 个输出 token（`gemini-3.5-flash`）。

还没做的计划项：用量计数只显示本场 token 数，没有换算成金额（Gemini 单价未核实，没写进配置）。

### 13.1 上机实测（2026-10-31，游戏关闭后）

- **本地 Qwen3-4B 评测**（`eval/reports/2026-10-31-local-v3.md`）：卡片 99%、纠错 98%、库外词 83%、judge 89%、signal 69%、注入基线 4/4（靠 `injection.py` 代码剥离；单靠 prompt 只有 2/4），整句中位数 0.72 s。signal 不可靠 → 本地版不显示徽章。
- **Gemini flash 终版**（`2026-10-31-gemini-flash-v6.md`）：卡片 100%、纠错 99%、库外词 100%、judge 98%、signal 92%、注入基线 4/4，首字 1.31 s、整句 2.02 s。
- **音频回放**（110 s 真实音频，实时速度，不出声）：

  | 配置 | 引擎 CPU 均值 / 峰值 | 说完 → 卡片 | 说完 → 解释 |
  |---|---|---|---|
  | 安装包·在线：Parakeet CPU + Gemini | 555% / 890%（约 5.5 核） | 即时 | 2.04 s |
  | 安装包·本机：Parakeet CPU + Qwen | 561% / 913% | 即时 | 0.64 s |
  | 开发：Confucius GPU + Qwen | 179% / 230% | 即时 | 0.71 s |

- **显存**（Windows 拿不到单进程显存，测的是整卡增量）：Qwen3-4B（8k 上下文）3.8 GB，Confucius 3.6 GB，合计 7.5 GB。`gpu.py` 阈值已按实测改为 4.4 GB / 8.4 GB。
- **真实下载**：speech 1.15 GB 用时 68 s、local 3.15 GB 用时 215 s，SHA-256 全部通过；下载的 llama.cpp CUDA 版和 Qwen 在回放 B 里直接用上了。
- **桌面窗口**：打包后的程序启动了 `engine\engine.exe`；窗口在运行（置顶、可响应），全屏截图里看不到它 → 防截屏有效；关窗口时引擎一起退出；脚本结束后模型服务也随之退出（Job Object 生效）。

**新风险（最大）**：CPU 语音识别在这台 16 线程台式机上吃掉约 5.5 核；4 核笔记本很可能跟不上实时。对策候选：去掉 nemo-80ms 预览（只留 Parakeet 定稿）、降低 Parakeet 重解码频率、或 GPU 机器上改用 GPU 识别。需要在一台普通笔记本上实测。

**质量观察**：改写对原话非常忠实，但很多时候基本是原话加「The candidate says」，术语原样保留（"made the Kafka consumers idempotent"），通俗化主要靠卡片。是否需要更「白话」的改写，要等 HR 实际用过再定。

### 13.2 白话改写与首场实测修正（2026-11-01）

10/31 晚用户与 ChatGPT 语音做了一场模拟面试（本地版；导出在仓库外 `exports/techbridge-test-2026-10-31/`）。据此改了：

- **改写不再复述原话**：prompt 要求先把「谁做的」写对，再把术语换成说明「是什么」的日常词（不许加原理、代价、例子，不展开缩写）。用那场的 15 段候选人发言测：逐字照抄（4 词连续片段占比）Gemini 36% → 2%、本地 52% → 1%；没解释就照搬的术语 28 / 21 个 → 0 / 4 个。
- **忠实度检查补漏**：改写里多出原话没说的计价周期（"per month"）算违规；"Australia" 可由 "Australian" 支持；"a / a single / a couple" 支持 one / two；"one seventy" 读作 170。解释调用上限 500 → 1000 token（本地长句曾被截断成坏 JSON）。
- **185 句评测**（之前 → 现在）：Gemini judge 98% → 95%、改写保留 100% → 97%、库外词 100% → 79%（多为 proof of concept 这类已在白话里解释的普通短语）、signal 92% → 86%；本地 judge 89% → 91%、保留 100% → 98%、库外词 83% → 81%、signal 69% → 66%。中间一版把 "I built" 写成 "their team built"（本地 judge 跌到 79%），已靠「先写对是谁做的」修回。报告：`eval/reports/2026-11-01-gemini-v10-plain.md`、`2026-11-01-local-v6-plain.md`。
- **管线**：ASR 在句中切开的定稿最多等 1.2 s 拼上后半句再解释；"You too." 这类不足 4 词且无术语的客套话不解释（但被切开句子的后半段照常解释）。
- **对话记录**：每段解释下面记下术语、signal、建议追问；被忠实度检查拦下时写明原因，不再出现 `plain: None`。
- **VC++ 运行库**：llama.cpp 发布包不带 `VCRUNTIME140.dll`，干净的 Windows 可能没有；启动 llama-server 时把引擎自带的运行库目录放进它的 PATH。未在干净机器上实测。
- **卸载**：NSIS 卸载程序只删它装的文件，`models/`、`settings.json`、`transcripts/` 会留下（勾选「删除应用数据」删的是 `app.techbridge.desktop` 目录，不是这里）。
