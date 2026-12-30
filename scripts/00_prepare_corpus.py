"""00_prepare_corpus.py —— 语料切块并“先隔离分组，再出题”

为什么先按大块分组隔离再切块出题？
  如果先把整篇文章切成互相重叠的小块再随机分到 train / test，
  同一段话甚至只差 10 个字的孪生片段会一边进训练集、一边进测试集，导致考试虚高分。
  本脚本先把原文按句子切成【互不重叠】的大块(group_id)，再在每个大块内部切出题小片段；
  训练/验证/测试按 group_id 分配，保证三个集合之间没有任何重叠文字。
"""
import argparse
import json
import random
import re
from pathlib import Path


def read_clean_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("【说明】") or s.startswith("#"):
            continue
        lines.append(s)
    return "\n".join(lines)


def split_sentences(text: str) -> list:
    parts = re.split(r"(?<=[。！？!?])\s*|\n", text)
    return [p.strip() for p in parts if p and p.strip()]


def make_groups_for_file(source_file: str, text: str, block_chars: int) -> list:
    """按句子累积成约 block_chars 大的不重叠块；末尾太短的小块并入上一块。"""
    sentences = split_sentences(text)
    blocks = []
    cur = []
    cur_len = 0
    for s in sentences:
        cur.append(s)
        cur_len += len(s)
        if cur_len >= block_chars:
            blocks.append("".join(cur))
            cur, cur_len = [], 0
    if cur:
        tail = "".join(cur)
        if blocks and len(tail) < block_chars * 0.4:
            blocks[-1] = blocks[-1] + tail
        else:
            blocks.append(tail)
    return [{"source_file": source_file, "group_text": b} for b in blocks]


def slice_chunks_in_group(group_text: str, chunk_chars: int, overlap: int) -> list:
    """在大块内部切带重叠的小片段（所有片段共享同一个 group_id）。"""
    overlap = max(0, min(overlap, chunk_chars // 2))
    step = chunk_chars - overlap
    chunks = []
    start = 0
    n = len(group_text)
    while start < n:
        piece = group_text[start : start + chunk_chars].strip()
        if len(piece) >= 80:  # 太短的零头片段丢弃，避免出题信息不足
            chunks.append(piece)
        if start + chunk_chars >= n:
            break
        start += step
    if not chunks and group_text.strip():
        chunks.append(group_text.strip())
    return chunks


def allocate_splits(n_groups: int, val_ratio: float, test_ratio: float) -> tuple:
    """返回 (n_train, n_val, n_test)，组数 >=3 时保证三个集合均非空。"""
    if n_groups == 0:
        return 0, 0, 0
    if n_groups < 3:
        # 组数太少无法三者兼顾，优先保证 train 和 test
        n_train = 1
        n_test = n_groups - n_train
        return n_train, 0, n_test
    n_val = max(1, round(n_groups * val_ratio))
    n_test = max(1, round(n_groups * test_ratio))
    while n_val + n_test > n_groups - 1 and n_val > 1:
        n_val -= 1
    while n_val + n_test > n_groups - 1 and n_test > 1:
        n_test -= 1
    n_train = n_groups - n_val - n_test
    return n_train, n_val, n_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/raw_docs")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--block_chars", type=int, default=1800, help="隔离大块的近似字数（同一块内小片段永不跨集合）")
    ap.add_argument("--chunk_chars", type=int, default=650, help="出题用的小片段目标字数")
    ap.add_argument("--overlap", type=int, default=80, help="同一大块内部相邻小片段重叠字数")
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--test_ratio", type=float, default=0.10)
    ap.add_argument("--by_file", action="store_true",
                    help="按整篇文档（文件）为单位隔离划分 train/val/test：同一篇文章的所有段落只进入一个集合，防同文主题近似泄露（推荐正式实验使用）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in in_dir.glob("*") if p.suffix.lower() in (".txt", ".md")])
    if not files:
        raise SystemExit(f"未在 {in_dir} 找到 .txt 或 .md 资料文件，请先放入资料。")

    if args.by_file:
        # 每个文件就是一个隔离大单位（source_file 唯一，内部再切小片段出题）
        doc_items = []
        for fp in files:
            txt = read_clean_text(fp)
            if len(txt) < 200:
                print(f"跳过内容过短（<200字）的文件: {fp.name} ({len(txt)}字)")
                continue
            doc_items.append({"source_file": fp.name, "text": txt})
        n_docs = len(doc_items)

        def topic_bucket(filename: str, first_line: str = "") -> str:
            """按标题（文件首行）或文件名粗分作物大类，用于分层抽样，保证各集合作物结构相近。"""
            f = first_line[:60] + " " + filename
            rules = [
                ("葱姜蒜类", ["大蒜", "蒜", "韭菜", "大葱", "洋葱", "生姜"]),
                ("小麦", ["小麦"]),
                ("玉米", ["玉米"]),
                ("水稻", ["水稻", "稻", "秧"]),
                ("油料豆科", ["大豆", "油菜", "花生"]),
                ("薯类杂粮棉", ["马铃薯", "甘薯", "红薯", "土豆", "棉花", "谷子", "高粱", "杂粮"]),
                ("蔬菜茄果瓜菜", ["番茄", "西红柿", "黄瓜", "辣椒", "茄子", "白菜", "甘蓝", "萝卜", "芹菜", "蔬菜", "菜", "瓜"]),
                ("果茶菌", ["果树", "苹果", "柑橘", "梨", "桃", "葡萄", "茶", "菌", "菇"]),
            ]
            for name, kws in rules:
                if any(k in f for k in kws):
                    return name
            return "综合其他"

        buckets = {}
        for di, d in enumerate(doc_items):
            first_line = d["text"].splitlines()[0] if d["text"] else ""
            buckets.setdefault(topic_bucket(d["source_file"], first_line), []).append(di)

        rng = random.Random(args.seed)
        sp_of_doc = {}
        for bname in sorted(buckets):
            idxs = buckets[bname][:]
            rng.shuffle(idxs)
            n = len(idxs)
            if n >= 4:
                nv = max(1, round(n * args.val_ratio))
                nt = max(1, round(n * args.test_ratio))
                if nv + nt >= n:
                    nt = 1
                    nv = max(1, n - nt - 1)
                if nv + nt >= n:
                    nv = 0
                ntr = n - nv - nt
            else:
                # 桶内不足 4 篇时先全部放训练集，避免小桶独占测试集
                nv, nt, ntr = 0, 0, n
            for p, di in enumerate(idxs):
                sp_of_doc[di] = "train" if p < ntr else ("val" if p < ntr + nv else "test")
        # 若全局 val 或 test 为空（文档总数太少时），回退到全局补齐
        all_sorted = sorted(sp_of_doc)
        if not any(v == "val" for v in sp_of_doc.values()):
            cand = [di for di in range(n_docs) if sp_of_doc[di] == "train"][:3]
            for di in cand:
                sp_of_doc[di] = "val"
        if not any(v == "test" for v in sp_of_doc.values()):
            cand = [di for di in range(n_docs) if sp_of_doc[di] == "train"][:max(1, round(n_docs * args.test_ratio))]
            for di in cand:
                sp_of_doc[di] = "test"

        records = []
        summary = {
            "split_unit": "file",
            "num_docs_total": n_docs,
            "num_groups_total": 0,
            "ratios_param": {"val": args.val_ratio, "test": args.test_ratio},
            "block_chars": args.block_chars,
            "chunk_chars": args.chunk_chars,
            "splits": {
                sp: {"num_files": 0, "num_groups": 0, "num_chunks": 0, "chars": 0, "group_ids": [], "files": []}
                for sp in ("train", "val", "test")
            },
        }
        g_counter = 0
        for di, d in enumerate(doc_items):
            sp = sp_of_doc[di]
            summary["splits"][sp]["num_files"] += 1
            summary["splits"][sp]["files"].append(d["source_file"])
            # 文档内部按非重叠大块切（保证同一大块 id 也只在本 split），再在大块内切重叠小片段
            file_blocks = make_groups_for_file(d["source_file"], d["text"], args.block_chars)
            summary["splits"][sp]["num_groups"] += len(file_blocks)
            summary["num_groups_total"] += len(file_blocks)
            for fb in file_blocks:
                g_counter += 1
                gid = f"g_{g_counter:05d}"
                summary["splits"][sp]["group_ids"].append(gid)
                sub_chunks = slice_chunks_in_group(fb["group_text"], args.chunk_chars, args.overlap)
                for ci, ctext in enumerate(sub_chunks):
                    records.append({
                        "chunk_id": f"{gid}_c{ci:02d}",
                        "group_id": gid,
                        "source_file": d["source_file"],
                        "split": sp,
                        "text": ctext,
                    })
        for r in records:
            summary["splits"][r["split"]]["chars"] += len(r["text"])
            summary["splits"][r["split"]]["num_chunks"] += 1

        order_map = {"train": 0, "val": 1, "test": 2}
        records.sort(key=lambda r: (order_map[r["split"]], r["chunk_id"]))
        with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / "corpus_split_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"=== 语料切分完成（按整篇文档隔离，seed={args.seed}）===")
        for sp in ("train", "val", "test"):
            s = summary["splits"][sp]
            print(f"  {sp:5s}: {s['num_files']:3d} 篇文档, {s['num_chunks']:4d} 个小片段, {s['chars']} 字")
        print(f"输出文件: {(out_dir / 'chunks.jsonl').resolve()}")
        return

    groups = []
    for fp in files:
        txt = read_clean_text(fp)
        if len(txt) < 100:
            print(f"跳过内容过短的文件: {fp.name} ({len(txt)}字)")
            continue
        groups.extend(make_groups_for_file(fp.name, txt, args.block_chars))

    for idx, g in enumerate(groups, 1):
        g["group_id"] = f"g_{idx:05d}"

    rng = random.Random(args.seed)
    order = [g["group_id"] for g in groups]
    rng.shuffle(order)
    n_tr, n_val, n_te = allocate_splits(len(groups), args.val_ratio, args.test_ratio)
    split_of_idx = {}
    for pos, gi in enumerate(order):
        if pos < n_tr:
            sp = "train"
        elif pos < n_tr + n_val:
            sp = "val"
        else:
            sp = "test"
        split_of_idx[gi] = sp

    records = []
    summary = {
        "num_groups_total": len(groups),
        "ratios_param": {"val": args.val_ratio, "test": args.test_ratio},
        "block_chars": args.block_chars,
        "chunk_chars": args.chunk_chars,
        "splits": {
            sp: {"num_groups": 0, "num_chunks": 0, "chars": 0, "group_ids": []}
            for sp in ("train", "val", "test")
        },
    }

    for g in groups:
        gid = g["group_id"]
        sp = split_of_idx[gid]
        summary["splits"][sp]["num_groups"] += 1
        summary["splits"][sp]["group_ids"].append(gid)
        sub_chunks = slice_chunks_in_group(g["group_text"], args.chunk_chars, args.overlap)
        for ci, ctext in enumerate(sub_chunks):
            records.append({
                "chunk_id": f"{gid}_c{ci:02d}",
                "group_id": gid,
                "split": sp,
                "source_file": g["source_file"],
                "text": ctext,
            })

    # 按 split 与 chunk_id 排序输出，保证可复现
    order_map = {"train": 0, "val": 1, "test": 2}
    records.sort(key=lambda r: (order_map[r["split"]], r["chunk_id"]))
    for r in records:
        s = summary["splits"][r["split"]]
        s["num_chunks"] += 1
        s["chars"] += len(r["text"])

    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "corpus_split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== 语料切分完成 ===")
    for sp in ("train", "val", "test"):
        s = summary["splits"][sp]
        print(f"  {sp:5s}: {s['num_groups']:3d} 个隔离组, {s['num_chunks']:4d} 个小片段, {s['chars']} 字")
    print(f"输出文件: {(out_dir / 'chunks.jsonl').resolve()}")


if __name__ == "__main__":
    main()
