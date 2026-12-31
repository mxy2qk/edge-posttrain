"""01_gen_teacher_data.py —— 调用教师 API 基于语料出题并生成“同源思维链 + 短答案”

核心特性：
1. 严格继承 chunk 的 split（train/val/test 分别从自己的语料片段出题，绝不交叉）。
2. 每个问题只调用一次教师写出【推理过程】【最终答案】【评分要点】；
   - target_cot   = 【推理过程】+【最终答案】 -> 给 M1（思维链蒸馏 SFT）
   - target_short = 直接抽取出的【最终答案】   -> 给 M_sft（普通短答案 SFT）
   二者问题一字不差、最终结论严格一致，唯一变量是是否有推理过程。
3. 断点续传：已成功的题目写入 cache_answers.jsonl，重跑自动跳过；失败/被拒的下次自动重试。
4. --mock 模式：不调 API、不花钱，用本地模拟文本走通完整解析/清洗/落盘流程，用于先验证代码。

运行示例：
  # 离线测试（0 成本）
  python scripts/01_gen_teacher_data.py --mock --limit_per_split 2 --questions_per_chunk 2
  # 小样本 API 试跑（每个集合先各跑 2 个语料组，检查质量与花费后再全量）
  python scripts/01_gen_teacher_data.py --provider deepseek --limit_per_split 2 --questions_per_chunk 4
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (
    dedup_questions,
    extract_json_array,
    parse_teacher_answer,
)

PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "sophnet": {
        "base_url": "https://www.sophnet.com/api/open-apis/v1",
        "model": "DeepSeek-V4.1-Flash-1214",
        "api_key_env": "SOPHNET_API_KEY",
    },
}

QUESTION_SYS = "你是一名严谨的农业考试命题专家。只依据给定资料命题，不编造资料外的具体标准数值。"

ANSWER_SYS = "你是一位严谨的农业技术专家。请基于给定参考资料与自身专业知识，给出准确、可执行、不自相矛盾的回答。"


def build_question_prompt(chunk_text: str, n_q: int, input_with_context: bool) -> str:
    self_contained_rule = (
        "每道题必须【自包含】：写清具体作物/对象与前提条件，让学生不看参考资料也能明白在问什么，"
        "禁止出现“这种情况”“该病”“它”等没有指明对象的指代词。"
        if not input_with_context
        else "每道题可以结合给定参考资料提问，写清作物/对象，表述清楚完整。"
    )
    return f"""请根据下面的【参考资料】设计 {n_q} 道高质量专业问答题，用于测试学生的大模型能力。

【参考资料】
{chunk_text}

命题要求：
1. {self_contained_rule}
2. 题型尽量多样，覆盖：概念与标准判断、原因机理分析、情境诊断与处理措施、方案比较或误区纠正、关键条件/数值辨析。
3. 避免“是什么”一句话就能查到的纯名词解释占多数，多出有思考价值的题目。
4. 严格输出 JSON 数组（不要输出 markdown 代码块以外的多余解释文字），格式：
[{{"question": "题目文字", "qtype": "原因机理"}}, {{"question": "题目文字", "qtype": "情境处理"}}]
"""


def build_answer_prompt(question: str, context: str, input_with_context: bool) -> str:
    return f"""请回答下面这道农业专业问题。下面的【参考资料】供你核对专业事实与参数；如果你知道更规范的专业表述可以补充，但不要编造资料外的具体药剂剂量或标准限值。

【参考资料】
{context}

【用户问题】
{question}

请【严格】按下面三行格式输出（不要输出代码块围栏，不要加前言后记）：
【推理过程】150～320字，分2～4步：先核对问题中的作物与生育条件，再分析原因机理/判断依据，最后推导合理措施或结论。
【最终答案】1～3句话（40～90字），直接给出结论或措施。必须【自包含】：不看推理过程单读这句话也能明白该做什么、关键条件或数值是什么，严禁写“如上所述”“综上”“采取上述措施”等指代词。
【评分要点】用中文分号“；”分隔的 3～5 个评分短语（每个短语5～20字），用于老师判卷核对答案是否答到关键点，例如“控制速效氮肥投入；中耕松土抑制徒长；叶面补施磷钾肥”
"""


def build_repair_prompt(bad_raw: str, question: str) -> str:
    return f"""下面这份回答的格式或简洁度不合格，请【严格】修正后重新按指定三行格式输出（不要代码块、不要额外说明）。
要求：
1. 【推理过程】保留合理推理并润色到 100～300 字；
2. 【最终答案】压缩成 1～2 句（40～90 字）的自包含结论，不改变原结论核心意思与数值，不得出现“如上所述/综上”等指代词；
3. 【评分要点】给出 3～5 个短语，用中文分号“；”分隔。

【用户问题】
{question}

【待修正的原回答】
{bad_raw}
"""


def mock_question_output(chunk: dict, n_q: int) -> str:
    """离线模拟出题：从片段提取开头短语构造自包含测试题，用于走通流程。"""
    txt = chunk["text"]
    clean_sents = [s.strip() for s in re.split(r"[。！？\n]", txt) if len(s.strip()) >= 12]
    items = []
    for i in range(min(n_q, max(1, len(clean_sents)))):
        s = clean_sents[i % len(clean_sents)]
        frag = re.sub(r"^(一|二|三|四|五|六|七|八|九|十)、", "", s)[:10]
        qtype = ["原因机理", "情境处理", "条件判断", "概念辨析"][i % 4]
        items.append({
            "question": f"在{frag}相关管理中，应遵循哪些关键原则，操作时要注意什么？",
            "qtype": qtype,
        })
    return json.dumps(items, ensure_ascii=False)


def mock_answer_output(question: str, context: str) -> str:
    """离线模拟教师三标签回答（走真实正则解析逻辑）。"""
    ctx_head = re.sub(r"\s+", "", context)[:38]
    reasoning = (
        f"首先核对题目所问的作物对象与生育阶段前提；其次结合栽培与植保原理分析关键因素，如“{ctx_head}”所反映的管理要点；"
        "再次权衡不同措施的利弊与副作用，避免盲目过量投入或操作不当造成二次伤害；最后按照先调环境与管理、后按需补救的顺序给出稳妥建议。"
    )
    final_answer = "依据作物生育阶段与苗情墒情确定管理措施，坚持适量适时原则，先改善环境条件再按需补充营养或防治，并加强后续效果观察。"
    key_points = "依据生育阶段与苗情确定措施；适量适时避免过量投入；先改善环境再按需补救并观察效果"
    return f"【推理过程】{reasoning}\n【最终答案】{final_answer}\n【评分要点】{key_points}"


class APIFatalError(RuntimeError):
    """所有 API key 都不可用（余额不足、鉴权失败等）。遇到后应立即停止整轮生成，而不是空跑剩余题目。"""


class APICaller:
    """OpenAI 兼容客户端封装，带重试、线程安全 token 统计；延迟 import openai 方便 mock 测试。

    支持多个 key 轮换：某个 key 返回 402（余额不足）或 401/403（鉴权失败）时自动停用它并切换到下一个 key，
    只有多余 key 全部不可用时才抛出 APIFatalError。限流(429)与网络错误只重试，不切换 key。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        api_keys: list | None = None,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        no_thinking: bool = False,
    ):
        from openai import OpenAI  # noqa: F401

        keys = [k for k in (api_keys or []) if k]
        if not keys:
            env_key = os.environ.get(api_key_env)
            keys = [env_key] if env_key else []
        if not keys:
            raise SystemExit(
                f"未找到 API 密钥。请用 --api_csv 指定密钥文件，或先设置环境变量 {api_key_env}：\n"
                f'  $env:{api_key_env} = "你的密钥"'
            )
        self._keys = keys
        self._client_for_key = [OpenAI(api_key=k, base_url=base_url, timeout=180.0) for k in keys]
        self._alive = [True] * len(keys)  # 该 key 是否仍可用
        self._key_lock = threading.Lock()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_thinking = no_thinking
        self._lock = threading.Lock()
        self.total_tokens = 0
        self.reasoning_tokens = 0
        self.truncated_calls = 0
        self.calls = 0
        self.key_switches = 0

    def _pick_client(self):
        """选一个仍可用的 key（轮询）。全部不可用时返回 (None, None)。"""
        with self._key_lock:
            n = len(self._keys)
            for off in range(n):
                i = (self.calls + off) % n
                if self._alive[i]:
                    return self._client_for_key[i], i
            return None, None

    def _disable_key(self, i: int, reason: str):
        with self._key_lock:
            if self._alive[i]:
                self._alive[i] = False
                self.key_switches += 1
                left = sum(self._alive)
                print(f"\n[密钥轮换] 第 {i + 1} 个 key 不可用（{reason}），已停用；剩余可用 key 数: {left}", flush=True)

    def chat(self, sys_prompt: str, user_prompt: str, temperature=None) -> str:
        temp = self.temperature if temperature is None else temperature
        extra_body = {"enable_thinking": False} if self.no_thinking else None
        last_err = None
        attempt = 0
        while attempt < 6:
            client, key_idx = self._pick_client()
            if client is None:
                raise APIFatalError(f"所有 API key 均不可用。最后一次错误: {last_err}")
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temp,
                    max_tokens=self.max_tokens,
                    extra_body=extra_body,
                )
                usage = getattr(resp, "usage", None)
                with self._lock:
                    self.calls += 1
                    if usage and getattr(usage, "total_tokens", None):
                        self.total_tokens += int(usage.total_tokens)
                    udetails = getattr(usage, "completion_tokens_details", None) if usage else None
                    rt = getattr(udetails, "reasoning_tokens", None) if udetails else None
                    if rt:
                        self.reasoning_tokens += int(rt)
                    if resp.choices and resp.choices[0].finish_reason == "length":
                        self.truncated_calls += 1
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:  # noqa: BLE001
                last_err = e
                code = getattr(e, "status_code", None)
                # 余额不足 / 鉴权失败 / 模型不存在：这个 key 重试无意义
                if code in (401, 402, 403):
                    self._disable_key(key_idx, f"HTTP {code}")
                    continue  # 立即换下一个 key，不计入重试次数
                if code == 404:
                    raise APIFatalError(f"模型不存在或接口地址错误 (HTTP 404): {e}") from e
                attempt += 1
                # 429 限流：退避时间加长（8s/16s/32s），避免并发堆积
                time.sleep(8 * (2 ** min(attempt - 1, 2)) if code == 429 else 2 ** attempt)
        raise RuntimeError(f"API 调用连续失败: {last_err}")


def load_api_csv(csv_path: str) -> dict:
    """从 API.csv 读取 url / keys / models（密钥只在内存使用，绝不打印或写入产物文件）。

    约定：顶格写“字段名:值”；缩进的行属于上一个字段的续行（同字段的多个取值，如多个 key 或多个模型）。
    支持的写法示例：
        url:https://www.sophnet.com/api/open-apis/v1
        key:第一个密钥
            第二个密钥
        model:DeepSeek-V4.1-Flash-1214
            qwen3.8-27b
    返回 base_url / keys（列表）/ models（列表）/ model（models 的第一个）。
    """
    raw = Path(csv_path).read_text(encoding="utf-8-sig")
    cfg = {"keys": [], "models": []}
    current = None  # 当前正在续写的字段：'url' | 'key' | 'model' | None
    for line in raw.splitlines():
        if not line.strip():
            continue
        indented = line[: len(line) - len(line.lstrip())] != ""
        s = line.strip()
        if not indented and ":" in s:
            k, v = s.split(":", 1)
            k, v = k.strip().lower(), v.strip()
            if k in ("url", "base_url", "endpoint"):
                current = "url"
                if v:
                    cfg["base_url"] = v
            elif k in ("key", "keys", "api_key", "apikey"):
                current = "key"
                if v:
                    cfg["keys"].append(v)
            elif k == "model":
                current = "model"
                if v:
                    cfg["models"].append(v)
            else:
                current = None
        elif current == "key":
            cfg["keys"].append(s)
        elif current == "model":
            cfg["models"].append(s)
        elif current == "url":
            cfg["base_url"] = s

    keys = [k for k in dict.fromkeys(cfg["keys"]) if k]
    models = [m for m in dict.fromkeys(cfg["models"]) if m]
    return {
        "base_url": cfg.get("base_url", ""),
        "keys": keys,
        "key": keys[0] if keys else "",
        "models": models,
        "models_available": models,
        "model": models[0] if models else "",
    }


def append_jsonl_locked(path: Path, obj: dict, lock: threading.Lock):
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def load_jsonl_by_key(path: Path, key_field: str) -> dict:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:  # noqa: BLE001 只容忍上次强制中断留下的半行 JSON 残行
                continue
            if isinstance(obj, dict) and key_field in obj:
                out[obj[key_field]] = obj
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--out_dir", default="data/generated")
    ap.add_argument("--provider", choices=["deepseek", "qwen", "sophnet"], default="deepseek")
    ap.add_argument("--base_url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api_key_env", default="")
    ap.add_argument("--api_csv", default="", help="可选：API.csv 路径，自动读取 url/key/model（密钥不打印、不落盘）")
    ap.add_argument("--max_tokens", type=int, default=8192, help="单次 API 最大输出 token 上限（思考型模型含思考 token，默认 8192 防截断）")
    ap.add_argument("--no_thinking", action="store_true", help="发送 enable_thinking=False 关闭模型内部思考（SophNet/DeepSeek 支持，省 token 提速）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--questions_per_chunk", type=int, default=4)
    ap.add_argument("--limit_per_split", type=int, default=0, help="每个集合最多处理多少个隔离组（0=全部；试跑建议设 2）")
    ap.add_argument("--train_max_groups", type=int, default=0, help="可选：训练集最多取多少个隔离大组出题（0=不限），用于控制训练样本规模")
    ap.add_argument("--eval_max_groups", type=int, default=0, help="可选：test 最多取多少个隔离大组出题（0=不限），用于把测试集控制在 200~300 题便于评测")
    ap.add_argument("--val_max_groups", type=int, default=0, help="可选：val 最多取多少个隔离大组出题（0=沿用 --eval_max_groups），用于控制验证集评估开销")
    ap.add_argument("--dedup_threshold", type=float, default=0.65)
    ap.add_argument("--input_with_context", action="store_true", help="开启后 user 输入包含参考资料（RAG模式）；默认关闭为闭卷自包含问答")
    ap.add_argument("--mock", action="store_true", help="离线模拟模式：不调 API 不花钱，只验证脚本流程")
    args = ap.parse_args()

    preset = PROVIDERS[args.provider]
    csv_cfg = load_api_csv(args.api_csv) if args.api_csv else {}
    base_url = args.base_url or csv_cfg.get("base_url") or preset["base_url"]
    model = args.model or csv_cfg.get("model") or preset["model"]
    api_key_env = args.api_key_env or preset["api_key_env"]
    api_keys = csv_cfg.get("keys") or ([csv_cfg["key"]] if csv_cfg.get("key") else [])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_cache_path = out_dir / "cache_questions.jsonl"
    a_cache_path = out_dir / "cache_answers.jsonl"
    q_lock = threading.Lock()
    a_lock = threading.Lock()

    if args.mock:
        print("【警告】当前为 --mock 离线模拟模式：不调 API、不花钱，生成内容仅用于测试脚本流程，严禁作为论文实验数据！")
        api = None
    else:
        print(
            f"[API 配置] base_url={base_url} | model={model} | max_tokens={args.max_tokens} | "
            f"no_thinking={args.no_thinking} | 密钥来源={'--api_csv' if api_keys else api_key_env}"
            f"（共 {len(api_keys) if api_keys else 1} 个 key，内容不打印）"
        )
        api = APICaller(
            base_url, model, api_key_env,
            api_keys=api_keys,
            max_tokens=args.max_tokens,
            no_thinking=args.no_thinking,
        )

    chunks = [json.loads(l) for l in open(args.chunks, encoding="utf-8") if l.strip()]
    order_map = {"train": 0, "val": 1, "test": 2}
    chunks.sort(key=lambda r: (order_map[r["split"]], r["chunk_id"]))

    # 按隔离组限制试跑规模（每个 split 各取前 N 个 group 的全部小片段）
    allowed_groups = {sp: set() for sp in order_map}
    for r in chunks:
        gset = allowed_groups[r["split"]]
        if args.limit_per_split <= 0 or len(gset) < args.limit_per_split or r["group_id"] in gset:
            gset.add(r["group_id"])
    # 分别在 train / val / test 内部限制最大组数（不跨 split，保持文件级/块级隔离）
    for sp, cap in (("train", args.train_max_groups), ("val", args.val_max_groups or args.eval_max_groups), ("test", args.eval_max_groups)):
        if cap > 0:
            allowed_groups[sp] = set(sorted(allowed_groups[sp])[:cap])
    selected_chunks = [r for r in chunks if r["group_id"] in allowed_groups[r["split"]]]

    # ---------------- Step A: 出题（按 chunk 并行 + 缓存） ----------------
    q_cache = load_jsonl_by_key(q_cache_path, "chunk_id")
    todo_q_chunks = [
        c for c in selected_chunks
        if c["chunk_id"] not in q_cache
    ]
    print(f"[Step A 出题] 选中片段 {len(selected_chunks)} 个，已完成缓存 {len(selected_chunks) - len(todo_q_chunks)} 个，待生成 {len(todo_q_chunks)} 个")

    def gen_questions_for_chunk(c):
        if args.mock:
            raw = mock_question_output(c, args.questions_per_chunk)
        else:
            raw = api.chat(
                QUESTION_SYS,
                build_question_prompt(c["text"], args.questions_per_chunk, args.input_with_context),
                temperature=0.8,
            )
        items = extract_json_array(raw)  # 统一在此解析 JSON 数组；格式坏会抛错并记为失败，下次自动重试
        payload = {"chunk_id": c["chunk_id"], "items": items}
        append_jsonl_locked(q_cache_path, payload, q_lock)
        return c["chunk_id"], items

    q_errors = []
    if todo_q_chunks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(gen_questions_for_chunk, c): c["chunk_id"] for c in todo_q_chunks}
            done_n = 0
            for fut in as_completed(futs):
                done_n += 1
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001
                    q_errors.append({"chunk_id": futs[fut], "error": str(e)})
                if done_n % 10 == 0 or done_n == len(todo_q_chunks):
                    print(f"  出题进度: {done_n}/{len(todo_q_chunks)} (出错 {len(q_errors)})")

    q_cache = load_jsonl_by_key(q_cache_path, "chunk_id")
    questions_all = []
    for c in selected_chunks:
        items = q_cache.get(c["chunk_id"], {}).get("items", [])
        for q in items:
            qtext = str(q.get("question", "")).strip()
            if not qtext:
                continue
            questions_all.append({
                "split": c["split"],           # 严格继承语料片段的 split，绝不串集
                "group_id": c["group_id"],
                "chunk_id": c["chunk_id"],
                "context": c["text"],
                "question": qtext,
                "qtype": str(q.get("qtype", "综合"))[:20],
            })

    # 每个 split 内部独立去重，并生成稳定 qid
    dedup_stats = {}
    questions_by_split = {}
    for sp in ("train", "val", "test"):
        sub = [q for q in questions_all if q["split"] == sp]
        kept, dropped = dedup_questions(sub, threshold=args.dedup_threshold)
        dedup_stats[sp] = {"before_dedup": len(sub), "dropped_dup": dropped, "kept": len(kept)}
        for q in kept:
            # 用内容哈希当固定 ID：先小样本试跑、再扩大全量时，相同题目的 qid 不变，缓存不会错位
            norm_q = re.sub(r"\s+", "", q["question"])
            q["qid"] = f"{sp}_" + hashlib.md5(f"{sp}|{norm_q}".encode("utf-8")).hexdigest()[:12]
        questions_by_split[sp] = kept
        with open(out_dir / f"questions_{sp}.jsonl", "w", encoding="utf-8") as f:
            for q in kept:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")

    all_kept_questions = [q for sp in ("train", "val", "test") for q in questions_by_split[sp]]
    print(f"[Step A 完成] 各集合题目数: " + ", ".join(f"{sp}={len(questions_by_split[sp])}" for sp in ("train", "val", "test")))

    # ---------------- Step B: 作答 + 同源抽取（按 qid 缓存成功项） ----------------
    a_cache = load_jsonl_by_key(a_cache_path, "qid")
    todo_qs = [q for q in all_kept_questions if q["qid"] not in a_cache]
    print(f"[Step B 作答] 总题数 {len(all_kept_questions)}，已成功缓存 {len(all_kept_questions) - len(todo_qs)}，本次待处理 {len(todo_qs)}")

    rejected_items = []    # 教师输出质量不合格（内容问题，重跑也会被拒）
    api_error_items = []   # API 调用异常（限流/网络/余额，重跑会自动重试）

    def process_one(q):
        if args.mock:
            raw1 = mock_answer_output(q["question"], q["context"])
        else:
            raw1 = api.chat(
                ANSWER_SYS,
                build_answer_prompt(q["question"], q["context"], args.input_with_context),
                temperature=0.3,
            )
        p1 = parse_teacher_answer(raw1)

        # 非致命但影响质量的问题（太短/指代词/过长）也尝试修复一次
        quality_bad = p1["has_fatal"] or any("过长" in s or "指代" in s for s in p1["issues"])
        raw_final, parsed = raw1, p1
        repair_used = False
        if quality_bad and not args.mock:
            repair_used = True
            raw2 = api.chat(
                ANSWER_SYS,
                build_repair_prompt(raw1, q["question"]),
                temperature=0.2,
            )
            p2 = parse_teacher_answer(raw2)
            # 只有在修复版不更差时才替换（致命问题更少，或消除质量警告）
            p2_bad = p2["has_fatal"] or any("过长" in s or "指代" in s for s in p2["issues"])
            if (not p2_bad) or (p1["has_fatal"] and not p2["has_fatal"]):
                raw_final, parsed = raw2, p2

        still_bad = parsed["has_fatal"] or any("过长" in s or "指代" in s for s in parsed["issues"])
        if still_bad:
            return None, {
                "qid": q["qid"],
                "split": q["split"],
                "question": q["question"],
                "issues": parsed["issues"],
                "raw_preview": raw_final[:300],
            }

        rec = {
            "qid": q["qid"],
            "id": q["qid"],
            "split": q["split"],
            "group_id": q["group_id"],
            "chunk_id": q["chunk_id"],
            "qtype": q["qtype"],
            "question": q["question"],
            "context": q["context"],
            "target_cot": parsed["target_cot"],
            "target_short": parsed["target_short"],
            "key_points": parsed["key_points"],
            "repair_used": repair_used,
            "warnings": [i for i in parsed["issues"] if not parsed["has_fatal"]],
        }
        append_jsonl_locked(a_cache_path, rec, a_lock)
        return rec, None

    if todo_qs:
        fatal_error = None  # 余额不足/鉴权失败等：记录后提前终止，剩余题目留待下次续跑
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, q): q for q in todo_qs}
            done_n = 0
            for fut in as_completed(futs):
                done_n += 1
                q_obj = futs[fut]
                if fatal_error is not None:
                    continue  # 已经决定中止：不再处理后续结果，直接排空
                try:
                    _, rej = fut.result()
                    if rej:
                        rejected_items.append(rej)
                except APIFatalError as e:
                    fatal_error = str(e)
                except Exception as e:  # noqa: BLE001 网络/限流异常：不写缓存，下次自动重试
                    api_error_items.append({
                        "qid": q_obj["qid"], "split": q_obj["split"],
                        "question": q_obj["question"], "error": f"API异常: {e}",
                    })
                if done_n % 20 == 0 or done_n == len(todo_qs):
                    print(f"  作答进度: {done_n}/{len(todo_qs)}")
        if fatal_error is not None:
            done_ok = len(a_cache_path.read_text(encoding="utf-8").splitlines()) if a_cache_path.exists() else 0
            print(
                f"\n【中止】检测到不可恢复的 API 错误，本轮生成提前停止：\n  {fatal_error}\n"
                f"  已成功作答的 {done_ok} 道题已写入缓存（不会重复计费）；"
                f"处理后重跑同一条命令即可从断点继续。"
            )

    # 汇总缓存中所有“当前选中题目”的成功记录
    a_cache = load_jsonl_by_key(a_cache_path, "qid")
    final_master = {sp: [] for sp in ("train", "val", "test")}
    for q in all_kept_questions:
        if q["qid"] in a_cache:
            rec = a_cache[q["qid"]]
            rec = dict(rec)
            rec["qid"] = q["qid"]  # 与 qid 对齐（保留 id 兼容）
            rec["id"] = q["qid"]
            final_master[q["split"]].append(rec)

    for sp in ("train", "val", "test"):
        with open(out_dir / f"master_{sp}.jsonl", "w", encoding="utf-8") as f:
            for rec in final_master[sp]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(out_dir / "rejected.jsonl", "w", encoding="utf-8") as f:
        for r in rejected_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # API 异常单独落盘，避免把余额/限流问题误读成“教师数据质量差”
    with open(out_dir / "api_errors.jsonl", "w", encoding="utf-8") as f:
        for r in api_error_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pending = {sp: len(questions_by_split[sp]) - len(final_master[sp]) for sp in ("train", "val", "test")}
    stats = {
        "mock_mode": args.mock,
        "teacher_model": None if args.mock else model,
        "base_url": None if args.mock else base_url,
        "max_tokens": args.max_tokens,
        "no_thinking": args.no_thinking,
        "input_with_context": args.input_with_context,
        "dedup_stats": dedup_stats,
        "accepted_per_split": {sp: len(final_master[sp]) for sp in ("train", "val", "test")},
        "pending_per_split": pending,   # 尚未成功作答的题数（重跑同一命令可续传）
        "rejected_quality_this_run": len(rejected_items),   # 质量不合格
        "api_errors_this_run": len(api_error_items),        # API 异常（可重试）
        "fatal_api_error": fatal_error if not args.mock else None,
        "api_calls": api.calls if api else 0,
        "api_total_tokens": api.total_tokens if api else 0,
        "api_reasoning_tokens": api.reasoning_tokens if api else 0,
        "api_truncated_calls": api.truncated_calls if api else 0,
    }
    for sp in ("train", "val", "test"):
        recs = final_master[sp]
        if recs:
            stats[f"avg_chars_{sp}"] = {
                "target_cot": round(sum(len(r["target_cot"]) for r in recs) / len(recs), 1),
                "target_short": round(sum(len(r["target_short"]) for r in recs) / len(recs), 1),
            }
    (out_dir / "generation_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== 数据生成完成 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"训练文件: {out_dir / 'master_train.jsonl'}")
    print(f"验证文件: {out_dir / 'master_val.jsonl'}")
    print(f"测试文件: {out_dir / 'master_test.jsonl'}")


if __name__ == "__main__":
    main()
