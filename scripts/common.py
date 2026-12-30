"""公共工具函数：标签解析、JSON 提取、问题去重、规则判分器。

本文件只依赖 Python 标准库，不需要显卡、不需要 torch，可直接单独运行测试。
"""
import json
import re
from collections import Counter
from pathlib import Path

# 默认基座：优先用课程文件夹内已下载好的本地模型（课程文件夹/models/Qwen2.5-1.5B-Instruct），没有则回退到 HuggingFace 模型名
_LOCAL_BASE = Path(__file__).resolve().parents[2] / "models" / "Qwen2.5-1.5B-Instruct"
DEFAULT_BASE_MODEL = str(_LOCAL_BASE) if (_LOCAL_BASE / "model.safetensors").exists() else "Qwen/Qwen2.5-1.5B-Instruct"

# 训练与评测统一使用同一个 system prompt，避免训练/推理格式不一致
DEFAULT_SYSTEM_PROMPT = "你是一位严谨的农业技术助手，请准确、规范地回答用户问题。"

# 最终答案里不应出现的“依赖上文指代”词
BAD_REFERENCES = ["如上", "上述", "综上", "前文", "如上所述", "上述措施", "这些措施"]


def strip_markdown_noise(text: str) -> str:
    """去掉大模型常加的 markdown 加粗符号和代码块围栏，方便稳定切分。"""
    t = (text or "").strip()
    t = t.replace("**", "").replace("__", "")
    t = re.sub(r"```(?:markdown|text|json)?", "", t)
    return t.strip()


def parse_teacher_answer(raw: str) -> dict:
    """解析教师输出，提取推理过程、自包含最终答案、评分要点。

    标准格式：
        【推理过程】...
        【最终答案】...
        【评分要点】要点1；要点2；要点3

    返回字段说明：
        target_cot   -> 用于 M1（思维链蒸馏）的训练目标：【推理过程】+【最终答案】（不含评分要点！）
        target_short -> 用于 M_sft（普通短答案）的训练目标：只取最终答案文本
        key_points   -> 只给判卷器用的评分要点列表，绝不放进训练目标，防止学生背评分表
        issues       -> 非致命/致命问题列表；致命问题在 has_fatal_issue 中标记
    """
    t = strip_markdown_noise(raw)
    issues = []

    m_reason = re.search(
        r"(?:【推理过程】|推理过程[:：]|【思考过程】)\s*([\s\S]*?)(?=(?:【最终答案】|最终答案[:：])|$)",
        t,
    )
    m_ans = re.search(
        r"(?:【最终答案】|最终答案[:：])\s*([\s\S]*?)(?=(?:【评分要点】|评分要点[:：])|$)",
        t,
    )
    m_kp = re.search(r"(?:【评分要点】|评分要点[:：])\s*([\s\S]+)$", t)

    reasoning = (m_reason.group(1).strip() if m_reason else "").strip("。 \n")
    final_answer = (m_ans.group(1).strip() if m_ans else "").strip()

    key_points = []
    if m_kp:
        raw_kps = re.split(r"[；;\n]+", m_kp.group(1).strip())
        for p in raw_kps:
            p = p.strip()
            p = re.sub(r"^[（(]?\d+[）)、．.]\s*", "", p)
            p = re.sub(r"^[-*•]\s*", "", p)
            p = p.strip("。；;，, \t")
            if len(p) >= 2:
                key_points.append(p)
        key_points = key_points[:5]

    has_fatal = False
    if len(reasoning) < 40:
        issues.append("推理过程缺失或过短(<40字)")
        has_fatal = True
    if not final_answer or len(final_answer) < 6:
        issues.append("最终答案缺失或过短(<6字)")
        has_fatal = True
    elif len(final_answer) > 160:
        issues.append(f"最终答案过长({len(final_answer)}字>160字，不像短答案)")

    if final_answer and any(bad in final_answer for bad in BAD_REFERENCES):
        issues.append("最终答案含上文指代词(不自包含)")

    if not key_points and final_answer:
        # 非致命回退：没解析到评分要点时，用最终答案本身作为唯一评分要点
        key_points = [final_answer]
        issues.append("评分要点为空，已回退用最终答案判分")

    target_cot = ""
    if reasoning and final_answer:
        target_cot = f"【推理过程】{reasoning}\n【最终答案】{final_answer}"

    return {
        "reasoning": reasoning,
        "final_answer": final_answer,
        "target_cot": target_cot,
        "target_short": final_answer,
        "key_points": key_points,
        "has_fatal": has_fatal,
        "issues": issues,
    }


def extract_final_from_model_output(text: str) -> tuple:
    """评测时从模型生成结果里抽最终答案。返回 (最终答案文本, 是否带规范标签)。"""
    raw = re.sub(r"```[\s\S]*?```", "", text or "")  # 先整块去掉尾部可能附带的 ```yaml 代码块
    t = strip_markdown_noise(raw)
    m = re.search(r"(?:【最终答案】|最终答案[:：])\s*([\s\S]+)$", t)
    ans = (m.group(1).strip() if m else t.strip())
    if not ans:
        ans = t.strip()
    ans = re.split(r"\n\s*\n", ans, maxsplit=1)[0].strip()  # 只取第一段核心结论
    return ans, bool(m)


def extract_json_array(text: str) -> list:
    """从模型输出中稳健提取 JSON 数组（兼容被 ```json 包裹或夹带说明文字的情况）。"""
    t = strip_markdown_noise(text)
    start = t.find("[")
    end = t.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("输出中未找到 JSON 数组 [ ... ]")
    snippet = t[start : end + 1]
    # 去掉末尾多余逗号
    snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
    data = json.loads(snippet)
    if not isinstance(data, list):
        raise ValueError("解析结果不是 JSON 列表")
    return [x for x in data if isinstance(x, dict) and str(x.get("question", "")).strip()]


def clean_chars(s: str) -> str:
    """只保留中英文与数字字符，去掉标点空格，用于中文字组匹配。"""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s or "").lower()


def char_ngrams(s: str, n: int = 3) -> set:
    c = clean_chars(s)
    if not c:
        return set()
    if len(c) <= n:
        return {c}
    return {c[i : i + n] for i in range(len(c) - n + 1)}


def jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


def dedup_questions(items: list, threshold: float = 0.65) -> tuple:
    """对同一 split 内的题目做贪心去重（字符 3-gram Jaccard 相似度）。
    输入 items 为含 question 字段的 dict 列表；返回 (保留列表, 去重丢弃数量)。
    """
    kept = []
    kept_ngrams = []
    dropped = 0
    for item in items:
        q = str(item["question"]).strip()
        qg = char_ngrams(q, 3)
        dup = False
        for kg in kept_ngrams:
            # 快速长度过滤
            if min(len(qg), len(kg)) / max(1, max(len(qg), len(kg))) < 0.35:
                continue
            if jaccard(qg, kg) >= threshold:
                dup = True
                break
        if dup:
            dropped += 1
        else:
            kept.append(item)
            kept_ngrams.append(qg)
    return kept, dropped


def _bigrams(s: str) -> Counter:
    c = clean_chars(s)
    if len(c) < 2:
        return Counter([c]) if c else Counter()
    return Counter(c[i : i + 2] for i in range(len(c) - 1))


def extract_numbers(s: str) -> list:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s or "")]


def score_answer(pred_final: str, gold_answer: str, key_points: list) -> dict:
    """规则判分器（训练和评测之外独立用于打分，无需 GPU）。

    指标含义：
        kp_hit_rate    : 严格要点命中率（每个要点的字符二元组召回率 >=0.5 或为子串记 1，取均值；0~1 比例）
        kp_soft_recall : 软要点覆盖率（不卡 0.5 二值阈值，直接对每个要点的字符二元组召回率取均值，连续值 0~1，
                         可避免“意思答对但措辞略不同”被 0/1 硬阈值一刀切错杀，作为补充指标一并报告）
        num_recall     : 关键数值召回率（标准答案中的数字在预测中以 ±3% 容差出现的比例；无数值题为 None）
        bigram_f1      : 与标准答案的字符二元组 F1（辅助参考指标）
    """
    pred_bg = _bigrams(pred_final)
    kp_list = [kp for kp in (key_points or [gold_answer]) if str(kp).strip()]
    kp_hits = 0
    kp_soft_sum = 0.0
    kp_scored = 0
    for kp in kp_list:
        kp_bg = _bigrams(kp)
        total = sum(kp_bg.values())
        if total == 0:
            continue
        hit = sum(min(cnt, pred_bg.get(bg, 0)) for bg, cnt in kp_bg.items())
        recall_kp = hit / total
        kp_soft_sum += recall_kp
        kp_scored += 1
        if recall_kp >= 0.5 or (clean_chars(kp) and clean_chars(kp) in clean_chars(pred_final)):
            kp_hits += 1
    kp_hit_rate = kp_hits / len(kp_list) if kp_list else 0.0
    kp_soft_recall = kp_soft_sum / kp_scored if kp_scored else 0.0

    gold_nums = extract_numbers(gold_answer)
    pred_nums = extract_numbers(pred_final)
    num_recall = None
    if gold_nums:
        hits = 0
        for g in gold_nums:
            tol = max(1e-6, abs(g) * 0.03)
            if any(abs(p - g) <= tol for p in pred_nums):
                hits += 1
        num_recall = hits / len(gold_nums)

    pred_set_bg = _bigrams(pred_final)
    gold_bg = _bigrams(gold_answer)
    overlap = sum(min(c, gold_bg.get(b, 0)) for b, c in pred_set_bg.items())
    p_prec = overlap / max(1, sum(pred_set_bg.values()))
    r_rec = overlap / max(1, sum(gold_bg.values()))
    f1 = 2 * p_prec * r_rec / max(1e-9, p_prec + r_rec)

    return {
        "kp_hit_rate": round(kp_hit_rate, 4),
        "kp_soft_recall": round(kp_soft_recall, 4),
        "num_recall": round(num_recall, 4) if num_recall is not None else None,
        "bigram_f1": round(f1, 4),
    }
