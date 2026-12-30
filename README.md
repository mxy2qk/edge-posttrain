# edge-posttrain：小模型领域后训练（阶段一：蒸馏 SFT 与同源短答案对照）脚本包

本脚本包覆盖**阶段一（冷启动 SFT）**全流程：语料隔离切分 → 教师 API 出题与思维链生成 → 同源抽取普通短答案 → 同配置训练 `M_sft` 与 `M1` → 统一规则判分与自动汇总表格 → 最优模型 FP16 合并（供后续 GGUF 量化）。
阶段二自我强化采样脚本已补写为 `scripts/06_rft_sample.py`（迭代 RFT / DPO 偏好对生成）。

> **当前状态（2026-12-30 暂停收尾快照）**：
> - **已完成**：`.venv` GPU 环境与 `models/` 基座就绪；GPU QLoRA 训练/推理/合并冒烟已实跑通过；正式官方农技语料已采集并切分（`data/raw_docs_official/` 共 466 篇 84.3 万字，切分结果在 `data/processed_official/`，按整篇文章 `--by_file` 隔离）；正式教师数据已部分生成并断点保存在 `data/generated_official_v1/`（已出 3449 道训练候选题，已完成 944 道训练题作答并导出到 `master_train.jsonl`）。
> - **进行中 / 待办**：剩余 2505 道训练题 + 100 道验证题 + 256 道测试题作答未跑（重跑 `01` 命令自动断点续传，已完成部分不重复扣费）；阶段一正式 `M_sft` vs `M1` 训练未开跑；RFT 训练执行与 DPO 训练脚本待阶段一完成后跑。
> - **严禁误用**：`data/mock_test/` 与 `data/processed/` 是演示假数据，`outputs/smoke_cot_fmt/` 是 9 条样本的冒烟权重，`data/trial_real_sophnet/` 与 `data/generated_official_v1/` 当前未完成版本都不能当作论文最终实验结果（正式实验请用补齐后的 `data/generated_official_v1` 重训并完整评测）。
> - **论文底稿**：已生成清理完范文残留的底稿 `../2026056321+计算机技术+王正午_报告底稿.docx`（由 `tools/make_clean_report_template.py` 生成）。

---

## 0. 环境与目录准备（按本机实测情况）

### 0.1 本机 Python 的坑（先读）

1. **不要直接用裸 `python`**：本机 PATH 里的 `python` / `python3` 指向 `WindowsApps\python.exe`（微软商店占位符），运行只会弹出商店提示。
2. 本机可用的 Python 来源有两个：
   - **`uv`**（已装在 `C:\Users\20527\.local\bin\uv.exe`，PowerShell 里通常可直接敲 `uv`）——用它新建干净的 `.venv`（**推荐，不污染旧环境**）。
   - **已有 conda 环境** `C:\Users\20527\Desktop\作业\深度学习(已完结)\.conda\anchorsim500m\python.exe`（Python 3.11，`torch 2.7.1+cu126` 且 `torch.cuda.is_available()=True`，已装 `transformers 4.57.1` / `peft 0.17.1` / `accelerate` / `matplotlib`，**缺 `bitsandbytes`、`datasets`、`openai`、`sentencepiece`**）。

### 0.2 方式 A：用 `uv` 在 `edge-posttrain` 下建独立环境（推荐，本次已建好）

在 **PowerShell** 中执行（若激活脚本被拦截，先运行 `Set-ExecutionPolicy -Scope Process Bypass -Force`）：

```powershell
cd C:\Users\20527\Desktop\作业\大模型原理与应用\edge-posttrain

uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# 本机实测最快的国内安装方式：绕过本地 7890 代理直连国内镜像（官方 PyTorch 源直连仅 ~0.3MB/s，SJTUG 镜像可达 ~5MB/s）
$env:NO_PROXY = "*"
$env:http_proxy = ""; $env:https_proxy = ""; $env:HTTP_PROXY = ""; $env:HTTPS_PROXY = ""
uv pip install torch==2.9.1+cu126 --index-url https://mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cu126
uv pip install -r requirements.txt matplotlib --index-url https://mirrors.aliyun.com/pypi/simple/
```

> **为什么建议新环境而不是直接复用旧 conda 环境 `anchorsim500m`**：实测发现 `anchorsim500m\python.exe` 这个解释器被系统拒绝写文件（连在 Temp 目录写小文件都报 `WinError 5 拒绝访问`），就算拿它训练到 `save_model` 保存权重时也会崩溃。而 `uv` 新建的 `.venv` 的 Python 已实测读写正常。

激活后命令行里直接用 `python ...` 即可。基座模型已下载到课程文件夹的 `models/Qwen2.5-1.5B-Instruct/`，脚本 `common.py` 中的 `DEFAULT_BASE_MODEL` 会自动找到它，所以训练/评测命令不传 `--model`/`--base` 也不会去网上重复下载。

### 0.4 关于模型下载

基座 `Qwen2.5-1.5B-Instruct` 已下载好放在课程文件夹 `models/Qwen2.5-1.5B-Instruct/`（ModelScope 直连下载，约 2.88 GiB）。`02`/`03`/`04` 默认会自动使用这个本地路径；只有当你显式传 `--model Qwen/Qwen3-4B-Instruct` 换其他未下载的模型时，才需要配 HuggingFace 镜像 `$env:HF_ENDPOINT = "https://hf-mirror.com"` 或改用 ModelScope 下载。

### 0.5 目录与数据文件对应关系（很重要，别串集）

```text
edge-posttrain/
├── data/
│   ├── raw_docs/                     # 放正式领域资料 .txt/.md（目前里面只有 3298 字的演示语料）
│   ├── processed/chunks.jsonl        # 00 脚本默认输出（当前是演示语料按 block=1100 切出的测试版，会被正式运行覆盖！）
│   └── generated/                    # 01 脚本默认输出目录
├── scripts/                          # 00～05 共 6 个流程脚本 + common.py 公共模块
├── outputs/                          # 训练产出的 LoRA 适配器与 train_summary.json
└── results/                          # 评测原始预测（<name>_predictions.jsonl）与汇总（<name>_summary.json / summary_table.*）
```

**三个默认路径坑，务必注意**：
- `00` 脚本默认写死覆盖 `data/processed/chunks.jsonl`；换正式语料后它会被覆盖（演示版备份在 `data/mock_test` 对应批次里，本身也不值钱，放心覆盖）。
- `01` 脚本默认输出到 `data/generated/`；如果你换 `--out_dir`（例如 `data/generated_full`），**后面 `03` 评测时必须同步传 `--test_data <同一目录>/master_test.jsonl`**，否则它会去读默认的 `data/generated/master_test.jsonl`。
- `03` 脚本对同一个 `--name` 会**直接覆盖**旧的 `_predictions.jsonl` 和 `_summary.json`。正式结果想保留多组对比，给不同的 `--name`，或及时备份 `results/`。

---

## 1. 第一步：零成本离线跑通流程（已验证通过，无需重做）

```powershell
# 若用 uv 建的 venv 已激活，直接敲 python；否则把 python 换成对应解释器路径
python scripts/00_prepare_corpus.py --input_dir data/raw_docs --out_dir data/mock_processed --block_chars 1100 --chunk_chars 450 --overlap 40
python scripts/01_gen_teacher_data.py --mock --chunks data/mock_processed/chunks.jsonl --questions_per_chunk 2 --out_dir data/mock_test
```

检查 `data/mock_test/master_*.jsonl`：
- `target_cot` 含 `【推理过程】…【最终答案】…`，`target_short` **只有**最终答案，二者 `question` 一致；
- `key_points` 只作判分依据，没有混进 `target_cot` 或 `target_short`。

---

## 2. 第二步：正式用 API 生成教师数据（先小样本试跑，再跑全量）

### 2.1 准备正式领域语料（官方语料已采集好；本节说明如何复跑或补充）

**当前正式语料已在 `data/raw_docs_official/`**：由中国农业农村信息网（`www.agri.cn`）“农事指导”和“作物病虫害”栏目采集的 **466 篇**官方文章（正文共 **84.3 万字**），出处与哈希清单位于 `data/raw_docs_official_meta.json` 与 `data/RAW_CORPUS_SOURCES.md`。复现采集命令：
`python tools/fetch_agri_corpus.py`

切分正式语料（按**整篇文章**隔离 + 作物分层抽样，保证同一篇文章绝不跨 train/val/test）：

```powershell
python scripts/00_prepare_corpus.py --input_dir data/raw_docs_official --out_dir data/processed_official --by_file --block_chars 1800 --chunk_chars 600 --overlap 60 --val_ratio 0.05 --test_ratio 0.10 --seed 42
```

若要换其他领域语料或扩充规模：把 UTF-8 编码的 `.txt` 放入新的输入目录（不要与演示文件 `data/raw_docs/示例语料_仅供流程测试.txt` 混在一起）。按实测 84 万字切出 280 个训练大组约产 3449 道训练题的经验，84 万～100 万字级官方语料已足够支撑三千题规模训练。

### 2.2 配置 API 并小样本试跑（已支持直接读取你的 API.csv）

`01` 脚本用 `openai` SDK 走 OpenAI 兼容接口，支持 `--provider sophnet` 直接读取上级目录的 `API.csv`（支持 `url:` / `key:` / `model:` 键值与后续行缩写的多个模型名；脚本只在内存读密钥，**绝不打印或写入结果文件**）。

**关于 `API.csv` 里的两个模型（2026-12-30 实测结论）**：
- `API.csv` 里填的是 `DeepSeek-V4.1-Flash-1214`（默认取第一个）和 `qwen3.8-27b`，接口地址 `https://www.sophnet.com/api/open-apis/v1`，两个都已实测连通。
- 这两个都是**带内部思考（reasoning）的模型**，`usage.completion_tokens_details.reasoning_tokens` 也计入 `max_tokens`！实测：若 `max_tokens=1600` 且开启内部思考，`DeepSeek-V4.1-Flash-1214` 内部思考就吃掉 1407 token，正文 `【最终答案】` 写到一半被截断，样本全部判废。
- 解决方式：脚本默认 `max_tokens` 已提高到 **8192**；并且实测 SophNet 支持顶层参数 `enable_thinking=False`——加上 **`--no_thinking`** 后，`DeepSeek-V4.1-Flash-1214` 单次作答从 ~7.7s 降到 **2.9s**，token 从 ~1500 降到 **~530**，三标签完整率依然很好（出题步骤质量要求高，可对比后决定出题是否开思考）。
- 若换用其他模型名（如 `qwen-plus`、`qwen3.8-max`），直接加 `--model "模型名"` 覆盖 CSV 默认模型即可（CSV 里的 `qwen3.8-27b` 想用时也加 `--model qwen3.8-27b`）。

```powershell
# 方式一（推荐）：直接用上级目录的 API.csv + SophNet + 关闭内部思考
python scripts/01_gen_teacher_data.py --provider sophnet --api_csv ../API.csv --no_thinking `
  --chunks data/processed_formal/chunks.jsonl --out_dir data/trial_gen --limit_per_split 2 --questions_per_chunk 4

# 想改用 CSV 里的第二个模型 qwen3.8-27b：
# python scripts/01_gen_teacher_data.py --provider sophnet --api_csv ../API.csv --model qwen3.8-27b --no_thinking ...

# 方式二：官方 DeepSeek（需自己设置环境变量 DEEPSEEK_API_KEY）
# $env:DEEPSEEK_API_KEY = "sk-你的DeepSeek密钥"
# python scripts/01_gen_teacher_data.py --provider deepseek ...
```

`--limit_per_split` 的单位是**隔离大组 `group`**，不是题目数（`2` 表示 train/val/test 各取前 2 个 `group_id` 的全部小片段）。**先人工读 10～20 条**，检查题目是否通顺自包含（闭卷模式下学生看不到原文，题干必须写全作物/条件）、`target_short` 是否简洁准确、`key_points` 是否合理。结果看 `data/trial_gen/generation_report.json`（其中 `api_total_tokens` 与 `api_truncated_calls` 可用来估算全量费用与核对截断率，`api_truncated_calls` 应接近 0）。

### 2.3 全量生成

试跑满意后，去掉 `--limit_per_split`（输出目录用全量正式目录，不要混用试跑目录）：

```powershell
python scripts/01_gen_teacher_data.py --provider sophnet --api_csv ../API.csv --no_thinking `
  --chunks data/processed_formal/chunks.jsonl --out_dir data/generated_full --questions_per_chunk 4
```

- **断点续传**：中途断了重跑同一命令即可，`qid` 按内容 MD5 生成不会错位；失败样本记在 `rejected.jsonl`，重跑会重试未缓存部分。
- **闭卷 vs RAG 输入**：默认学生只看 `question`（闭卷自包含问答）；若做路线 B 的 RAG，所有 `01` / `02` / `03` 命令统一加 `--input_with_context`（三个脚本都支持该参数，且 `02`/`03` 内部调用同一个 `format_user_content`，格式天然一致）。

---

## 3. 第三步：训练对照组 `M_sft` 与思维链组 `M1`（同配置训练）

训练前先做两件事（本机 6GB 显存）：
1. 关掉壁纸引擎（Wallpaper Engine）、多余浏览器标签等常驻占显存程序——实测桌面常驻已占约 **1.8GB / 6GB** 显存。
2. 先跑 `--epochs 0.5` 冒烟一次确认显存不 OOM 且 Loss 下降（可以把 `--out` 指向 `outputs/smoke_test`，正式跑时删掉）。

```powershell
# 本地基座路径（基座已下载在课程文件夹下的 models/ 目录，无需再联网下载）
$BASE = "../models/Qwen2.5-1.5B-Instruct"

# 训练普通短答案模型 M_sft
python scripts/02_train_sft.py --mode short `
  --model $BASE `
  --train_data data/generated_full/master_train.jsonl `
  --val_data data/generated_full/master_val.jsonl `
  --out outputs/lora_short_sft

# 训练思维链蒸馏模型 M1（除 --mode 和 --out 外，所有参数一字不差！）
python scripts/02_train_sft.py --mode cot `
  --model $BASE `
  --train_data data/generated_full/master_train.jsonl `
  --val_data data/generated_full/master_val.jsonl `
  --out outputs/lora_cot_sft
```

自检与排错要点：
- 看启动打印的 `【自检】第一条样本参与 Loss 的内容预览`：`short` 只应是短答案，`cot` 应以 `【推理过程】` 开头，**两者都不含问题原文**。
- 看 `[数据加载]` 里的 `超长丢弃` 数：`02` 对超过 `--max_length` 的样本**直接丢弃而不截断**。基于正式教师数据实测长度分布（`target_cot` p50=426、p95=564、p99=688 token），正式实验统一设 **`--max_length 768`**（思维链丢弃率仅 0.25%，短答案 0%），两组模型参数必须完全一致。
- 超参与方案一致：`r=16, alpha=32, lora_dropout=0.05, lr=2e-4, epochs=3, bf16, optim=paged_adamw_8bit, gradient_checkpointing=True, seed=42`；默认 `batch_size=2, grad_accum=8`（等效批量 16，实测 6GB 显存峰值仅约 2.6GB 且比 1×16 快 20%），按 `val` 的 `eval_loss` 自动加载最优 checkpoint。
- `outputs/lora_xxx/train_summary.json` 里的 `log_history` 可直接用 matplotlib 画 Loss 曲线。

---

## 4. 第四步：统一评测并自动生成论文对比表

```powershell
$BASE = "../models/Qwen2.5-1.5B-Instruct"
$TEST = "data/generated_full/master_test.jsonl"   # 必须与 --train_data 同一次生成的测试集！

# 1) 原始基座零样本基线 M0_zero
python scripts/03_eval_sft.py --name M0_zero --base $BASE --test_data $TEST

# 2) 普通短答案 SFT 模型 M_sft（直接挂 LoRA 测，不必先合并）
python scripts/03_eval_sft.py --name M_sft --base $BASE --adapter outputs/lora_short_sft --test_data $TEST

# 3) 思维链蒸馏模型 M1
python scripts/03_eval_sft.py --name M1 --base $BASE --adapter outputs/lora_cot_sft --test_data $TEST

# 汇总成 CSV 与 Markdown 表
python scripts/05_collect_results.py --order M0_zero M_sft M1
```

评测口径与公平性注意：
- **精度要三组统一**：默认三组都以 FP16 加载基座推理（约 3GB 显存 + KV cache；若桌面占显存导致 OOM，可三组**统一**加 `--load_in_4bit`，并在论文里注明统一 4bit 推理评测）。脚本已统一贪心解码（`do_sample=False`）与 `max_new_tokens=768`。
- **Few-shot 对照**：`03` 支持 `--prompt_prefix "<示例Q&A>"` 做 `M0_fewshot`（注意保持所有测试题前缀一致、且示例不得来自测试集）。
- **判分只看最终答案**：`03` 先调 `extract_final_from_model_output` 抽出 `【最终答案】` 段，再交给 `score_answer` 打分。这意味着**长思维链的错误逻辑本身不直接扣分，只通过最终答案体现**；`has_final_tag_rate` 只是描述列（`M_sft` 没学过标签，不因此扣分），汇总表第 8 列就是它。
- **人工复核（强烈建议写进报告）**：从 `results/*_predictions.jsonl` 中每个模型随机抽 50 题（共 100～150 条）人工按 `key_points` 盲评，对比规则判分与人工判分的一致率，写进“评价指标”小节防止被质疑字符串匹配失真。

---

## 5. 第五步：把选中的模型合并为纯 FP16 完整权重（供 GGUF 量化）

```powershell
$BASE = "../models/Qwen2.5-1.5B-Instruct"
python scripts/04_merge_lora.py --base $BASE --adapter outputs/lora_short_sft --out outputs/merged_short_fp16
python scripts/04_merge_lora.py --base $BASE --adapter outputs/lora_cot_sft   --out outputs/merged_cot_fp16
```

- 合并后的目录是标准 FP16 HuggingFace 模型。1.5B FP16 约 3GB，16GB 内存足够；**不要在 16GB 内存机器上合并 7B FP16**。
- GGUF 转换与量化：`llama-quantize` 等命令行工具已下载好放在 `tools/llama.cpp_bin/extracted/`（官方 release b13368 Windows CPU 版，`llama-quantize.exe`、`llama-cli.exe`、`llama-server.exe` 均实测可运行）。转换 `convert_hf_to_gguf.py` 需从 `ggml-org/llama.cpp` 仓库单独下载该 Python 脚本（需安装 `gguf` Python 包）。
- 量化后统一评测精度与速度用 `tools/bench_gguf.py`（自动调 `llama-server` 读取精确的 TTFT、tokens/s、模型体积并计算要点命中率，支持 `--launch_bin tools/llama.cpp_bin/extracted/llama-server.exe` 一键启停）。

---

## 6. 规则判分器说明（`common.py` 中 `score_answer`）

在抽取出的最终答案上计算三个指标：
- **要点命中率 `kp_hit_rate`**：每个评分要点的字符二元组（bigram）在预测答案中的召回比例 ≥0.5（或为子串）记命中，取命中要点比例。`summary` 中展示为百分数 `kp_hit_rate_pct`。
- **数值召回率 `num_recall`**：标准答案中的数字在预测中以 ±3% 容差出现的比例（无数字的题目不计入均值，`num_recall_pct` 可能为 `None`）。
- **Bigram-F1**：与标准答案的字符二元组 F1。

局限：它是词面重合类指标，对“意思对但换了说法”的答案可能低估，对“堆关键词但逻辑错”的短答案可能高估——所以第 4 步的人工盲评一致性实验很有必要。
