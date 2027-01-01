#!/usr/bin/env python3
"""build_report.py —— 生成《大模型原理与应用》实训报告完整 Word 文档

输入：
  - 作业参考要求/2026056321+计算机技术+王正午_报告底稿.docx（已清理范文残留的底稿）
  - edge-posttrain/results/report_stats.json（由 compute_report_stats.py 生成）
  - edge-posttrain/figures/report_v1/*.png（由 plot_report_figures.py 生成）

输出：
  - 课程根目录/2026056321+计算机技术+王正午.docx
  - edge-posttrain/results/report_build_check.json（字数、图表数、引用核对等自检结果）

运行（在 edge-posttrain/ 目录下）：
    ./.venv/Scripts/python.exe -B tools/build_report.py
"""
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape as _esc

ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = ROOT.parent
sys.path.insert(0, str(ROOT / "tools"))

from report_docx_lib import (  # noqa: E402
    CitationRegistry, F, TEXT_WIDTH_DXA, build_docx, figure_xml,
    heading1, heading2, heading3, p_xml, r_xml, tbl_xml,
)
import report_content_part1 as part1  # noqa: E402
import report_content_part2 as part2  # noqa: E402

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

FIG_FILES = {
    "pipeline": "fig1_pipeline.png",
    "loss": "fig2_loss_curves.png",
    "teacher": "fig3_teacher_judge.png",
    "rule": "fig4_rule_sensitivity.png",
    "info": "fig5_reasoning_info.png",
    "quant": "fig6_quantization_tradeoff.png",
    "gpu": "fig7_gpu_vs_cpu.png",
}


class DryCtx:
    """预扫描上下文：只记录标题、表格、图片的出现顺序与 key，不生成完整 XML"""

    def __init__(self, S, cite_reg):
        self.S = S
        self.els = []
        self.cite_reg = cite_reg
        self.h1_order = []
        self.h2_order = []  # list of (slug, num_str)
        self.tbl_keys = []
        self.fig_keys = []
        self.eq_nums = []
        self._h1_cnt = 0
        self._h2_cnt = 0
        self.h1_by_slug = {}

        self.P = lambda text, **kw: self.els.append(("P", text))
        self.H1 = self._H1
        self.H2 = self._H2
        self.H3 = lambda text: self.els.append(("H3", text))
        self.EQ = self._EQ
        self.TBL = self._TBL
        self.FIG = self._FIG
        self.P_affil = lambda s: ""
        self.P_mail = lambda: ""
        self.AbsCN = lambda s: ""
        self.EnAffil = lambda: ""
        self.cf = cite_reg.cite

    def __getitem__(self, key):
        return getattr(self, key)

    def _H1(self, text, slug=None):
        self._h1_cnt += 1
        self._h2_cnt = 0
        self.h1_order.append((slug, self._h1_cnt, text))
        if slug:
            self.h1_by_slug[slug] = self._h1_cnt

    def _H2(self, text, slug=None):
        self._h2_cnt += 1
        num_str = f"{self._h1_cnt}.{self._h2_cnt}"
        self.h2_order.append((slug, num_str))
        if slug:
            self.h1_by_slug[slug] = num_str

    def _EQ(self, inner, num):
        self.eq_nums.append(num)

    def _TBL(self, key=None, caption=None, **kw):
        if key is None:
            raise ValueError(f"每个表格必须指定语义 key: {caption}")
        self.tbl_keys.append(key)

    def _FIG(self, fname, caption, **kw):
        # 从文件名反查语义 slug
        rev = {v: k for k, v in FIG_FILES.items()}
        self.fig_keys.append(rev.get(fname, fname))


class RealCtx:
    def __init__(self, S, cite_reg, tab_map, fig_map, sec_map):
        self.S = S
        self.els = []
        self.cite_reg = cite_reg
        self.tab_map = tab_map
        self.fig_map = fig_map
        self.sec_map = sec_map
        self.image_map = {}  # rid -> path
        self._rid_counter = 200
        self._docpr_counter = 10
        self.fig_log = []
        self.tbl_log = []
        self.eq_log = []

        self.P = self._P
        self.H1 = self._H1
        self.H2 = self._H2
        self.H3 = lambda text: self.els.append(heading3(text))
        self.EQ = self._EQ
        self.TBL = self._TBL
        self.FIG = self._FIG

        self.P_affil = self._P_affil
        self.P_mail = self._P_mail
        self.AbsCN = self._AbsCN
        self.EnAffil = self._EnAffil

    def resolve_tokens(self, text):
        if not text:
            return text
        def rep_tab(m):
            k = m.group(1)
            if k not in self.tab_map:
                raise KeyError(f"正文引用了不存在的表格 key: {k}")
            return f"表{self.tab_map[k]}"

        def rep_fig(m):
            k = m.group(1)
            if k not in self.fig_map:
                raise KeyError(f"正文引用了不存在的图片 key: {k}")
            return f"图{self.fig_map[k]}"

        def rep_sec(m):
            k = m.group(1)
            if k not in self.sec_map:
                raise KeyError(f"正文引用了不存在的章节 slug: {k}")
            return self.sec_map[k]

        text = re.sub(r"表?\{tab:([a-zA-Z0-9_]+)\}", rep_tab, text)
        text = re.sub(r"图?\{fig:([a-zA-Z0-9_]+)\}", rep_fig, text)
        text = re.sub(r"\{sec:([a-zA-Z0-9_]+)\}", rep_sec, text)
        return text

    def cf(self, keys_str):
        return self.cite_reg.cite(keys_str)

    def __getitem__(self, key):
        return getattr(self, key)

    def _P(self, text, **kw):
        text = self.resolve_tokens(text)
        self.els.append(p_xml(text, style="11", first_line_chars=2, cite_formatter=self.cf))

    def _H1(self, text, slug=None):
        self.els.append(heading1(text))

    def _H2(self, text, slug=None):
        self.els.append(heading2(text))

    def _EQ(self, inner, num):
        self.eq_log.append(num)
        from omml_math import equation_block
        self.els.append(equation_block(inner, num, total_width_dxa=TEXT_WIDTH_DXA))

    def _TBL(self, headers, rows, caption, key=None, col_widths=None, note=None, **kw):
        idx = len(self.tbl_log) + 1
        self.tbl_log.append((key, idx, caption))
        if key in self.tab_map and self.tab_map[key] != idx:
            raise AssertionError(f"表 key {key} 编号不一致: 预算 {self.tab_map[key]} vs 实际 {idx}")
        # 解析单元格/表头/表注中的交叉引用 token
        headers = [self.resolve_tokens(str(h)) for h in headers]
        rows = [[self.resolve_tokens(str(c)) for c in row] for row in rows]
        caption_resolved = self.resolve_tokens(caption)
        cap_full = caption_resolved if caption_resolved.startswith("表") else f"表{idx}  {caption_resolved}"
        note_resolved = self.resolve_tokens(note) if note else None
        self.els.append(tbl_xml(headers, rows, col_widths=col_widths, caption=cap_full, note=note_resolved))

    def _FIG(self, fname, caption, width_dxa=8400):
        idx = len(self.fig_log) + 1
        self.fig_log.append((fname, idx, caption))
        fpath = ROOT / "figures" / "report_v1" / fname
        if not fpath.exists():
            raise FileNotFoundError(f"插图文件不存在: {fpath}")
        self._rid_counter += 1
        self._docpr_counter += 1
        rid = f"rId{self._rid_counter}"
        self.image_map[rid] = fpath
        caption_resolved = self.resolve_tokens(caption)
        cap_full = caption_resolved if caption_resolved.startswith("图") else f"图{idx}  {caption_resolved}"
        self.els.append(figure_xml(fpath, rid, self._docpr_counter, cap_full, width_dxa=width_dxa, cite_formatter=self.cf))

    def _P_affil(self, prefix):
        ppr = ('<w:pPr><w:pStyle w:val="Style27"/><w:spacing w:before="40" w:after="20"/>'
               '<w:ind w:firstLineChars="0" w:firstLine="0" w:hanging="0" w:left="0"/><w:jc w:val="center"/></w:pPr>')
        runs = (
            r_xml("1(", sz=17) +
            r_xml("【学校全称 学院全称,省份 城市 邮编】", color="C00000", sz=17, highlight="yellow") +
            r_xml(")", sz=17)
        )
        return f"<w:p>{ppr}{runs}</w:p>"

    def _P_mail(self):
        ppr = ('<w:pPr><w:pStyle w:val="Style27"/><w:spacing w:before="0" w:after="80"/>'
               '<w:ind w:firstLineChars="0" w:firstLine="0" w:hanging="0" w:left="0"/><w:jc w:val="center"/></w:pPr>')
        runs = r_xml("通讯作者: 王正午, E-mail: ", sz=17) + r_xml("【本人邮箱】", color="C00000", sz=17, highlight="yellow")
        return f"<w:p>{ppr}{runs}</w:p>"

    def _AbsCN(self, text):
        ppr = ('<w:pPr><w:pStyle w:val="Style34"/><w:tabs><w:tab w:val="left" w:pos="960"/></w:tabs>'
               '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:leftChars="0" w:hangingChars="0" w:hanging="0"/>'
               '<w:jc w:val="both"/></w:pPr>')
        runs = (
            r_xml("摘  要", bold=True, east_asia="黑体", sz=18)
            + r_xml(":\t", east_asia="楷体", sz=18)
            + r_xml(text, east_asia="楷体", sz=18)
        )
        return f"<w:p>{ppr}{runs}</w:p>"

    def _EnAffil(self):
        ppr = ('<w:pPr><w:pStyle w:val="DepartCorrespondhttp"/><w:spacing w:before="0" w:after="40"/>'
               '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0"/><w:jc w:val="center"/></w:pPr>')
        runs = r_xml("1(", sz=16) + r_xml("College Name, University Name, City Postcode, China", color="C00000", sz=16, highlight="yellow") + r_xml(")", sz=16)
        return f"<w:p>{ppr}{runs}</w:p>"


def pre_scan(S, cite_reg):
    """预扫描得到表格/图片/章节编号映射与参考文献编号顺序"""
    d = DryCtx(S, cite_reg)

    # 在干跑时把 H2 编号算准（更清晰的计数方式）
    h2_state = {"h1": 0, "h2": 0}
    slug_to_num = {}

    def H1(text, slug=None):
        h2_state["h1"] += 1
        h2_state["h2"] = 0

    def H2(text, slug=None):
        h2_state["h2"] += 1
        if slug:
            slug_to_num[slug] = f"{h2_state['h1']}.{h2_state['h2']}"

    d.H1 = H1
    d.H2 = H2

    # 记录表格和图片顺序（按它们被调用时的实际插入次序，而不是分别收集）
    order_of_tables = []
    order_of_figs = []
    _orig_tbl = d.TBL
    _orig_fig = d.FIG

    def TBL_rec(key=None, caption=None, **kw):
        order_of_tables.append(key)
        if key is not None and key not in order_of_tables[:-1]:
            pass

    def FIG_rec(fname, caption, **kw):
        rev = {v: k for k, v in FIG_FILES.items()}
        order_of_figs.append(rev.get(fname, fname))

    d.TBL = TBL_rec
    d.FIG = FIG_rec

    part1.build_part1(d)
    part2.build_part2(d)

    # 构建编号映射（同一个 key 多次插入视为同一表，正常情况下每个 key 只插入一次）
    tab_map = {}
    for i, k in enumerate(order_of_tables, 1):
        if k not in tab_map:
            tab_map[k] = i
    fig_map = {}
    for i, k in enumerate(order_of_figs, 1):
        if k not in fig_map:
            fig_map[k] = i

    return tab_map, fig_map, slug_to_num, cite_reg


def patch_cite_formatter(xml_text, cite_reg):
    """因为表格内的文本未经 body_runs 处理，如果正文引用只在表格中出现会漏登记；
    预扫描 dry-run 时 P 函数只记录文本未调用 cite_reg，所以这里先扫描所有 P 文本中的 [ref:...] 预先注册顺序。"""
    pass


def prescan_citations_and_refs(S):
    """预扫描所有正文段落的 [ref:...]，按出现顺序注册引用编号"""
    cite_reg = CitationRegistry(part2.REFERENCES)
    d = DryCtx(S, cite_reg)
    texts = []
    d.P = lambda text, **kw: texts.append(text)
    part1.build_part1(d)
    part2.build_part2(d)
    # 按顺序注册所有引用
    for t in texts:
        for m in re.finditer(r"\[ref:([^\]]+)\]", t):
            cite_reg.cite(m.group(1))
    return cite_reg


def main():
    S = json.loads((ROOT / "results/report_stats.json").read_text(encoding="utf-8"))

    # 1. 先预注册文献引用顺序（因为 References 列表在 part2 末尾生成，必须在运行 part2 前知道编号）
    cite_reg = prescan_citations_and_refs(S)
    # 检查正文中所有 ref key 都在 REFERENCES 中定义
    tab_map, fig_map, sec_map, cite_reg = pre_scan(S, cite_reg)

    # 2. 正式生成
    ctx = RealCtx(S, cite_reg, tab_map, fig_map, sec_map)
    part1.build_part1(ctx)
    part2.build_part2(ctx)

    src_template = COURSE_DIR / "作业参考要求" / "2026056321+计算机技术+王正午_报告底稿.docx"
    if not src_template.exists():
        src_template = COURSE_DIR / "2026056321+计算机技术+王正午_报告底稿.docx"
    if not src_template.exists():
        raise FileNotFoundError("找不到报告底稿模板 docx")

    out_docx = COURSE_DIR / "2026056321+计算机技术+王正午.docx"
    fallback_used = False
    try:
        with open(out_docx, "ab"):
            pass  # 测试是否被 Word 锁定
    except PermissionError:
        out_docx = COURSE_DIR / "2026056321+计算机技术+王正午_新版.docx"
        fallback_used = True
        print(f"[提示] 原文件正被 Word 打开占用，本次输出改存为: {out_docx.name}")

    build_docx(
        src_template,
        out_docx,
        ctx.els,
        ctx.image_map,
        header_text="王正午:小参数农技大模型思维链蒸馏与低比特量化的对照实证研究",
        cite_reg=cite_reg,
    )

    # 3. 自检
    with zipfile.ZipFile(out_docx) as zf:
        assert zf.testzip() is None, "zip 完整性校验失败"
        doc_bytes = zf.read("word/document.xml")
        root = ET.fromstring(doc_bytes)  # 若不合法 XML 这里抛异常
        styles = zf.read("word/styles.xml")
        ET.fromstring(styles)
        rels = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
        ct = ET.fromstring(zf.read("[Content_Types].xml"))

        # 收集所有文本（排除公式内 m:t 以分别统计）
        w_t_texts = [el.text or "" for el in root.iter(f"{{{W_NS}}}t")]
        full_w_text = "".join(w_t_texts)

        han_count = len(re.findall(r"[一-龥]", full_w_text))
        total_chars_no_space = len(re.sub(r"\s+", "", full_w_text))

        # 正文汉字（排除参考文献、摘要后的正文部分粗略统计：全文汉字为主即可，Word 字数统计对中文字符+英文单词计数）
        en_words = len(re.findall(r"[A-Za-z]+", full_w_text))
        word_like_count = han_count + en_words

        tbl_count = len(list(root.iter(f"{{{W_NS}}}tbl")))
        omath_count = len(list(root.iter(f"{{{M_NS}}}oMath")))
        blip_count = len(list(root.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip")))

        # 媒体文件数与声明
        media_files = [n for n in zf.namelist() if n.startswith("word/media/") and not n.endswith("/")]
        embedding_files = [n for n in zf.namelist() if n.startswith("word/embeddings/") and not n.endswith("/")]

        hdr_all = "".join(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("word/header")
        )

        # 检查交叉引用是否全部解析
        unresolved = re.findall(r"\{(?:tab|fig|sec):[^}]+\}", full_w_text)
        ref_tokens_unresolved = re.findall(r"\[ref:[^\]]+\]", full_w_text)

        # 中文摘要检查
        m_abs = re.search(r"摘\s*要:\t(.*?)关键词", full_w_text, re.S)
        abs_end_ok = bool(m_abs and "https://github.com/mxy2qk/edge-posttrain" in m_abs.group(1)[-60:])

        check = {
            "output_path": str(out_docx),
            "file_size_kb": round(out_docx.stat().st_size / 1024, 1),
            "chinese_characters_all": han_count,
            "word_like_count_zh_plus_en_words": word_like_count,
            "non_space_characters": total_chars_no_space,
            "table_count_w_tbl": tbl_count,
            "tbl_log_count": len(ctx.tbl_log),
            "figure_blip_count": blip_count,
            "media_file_count": len(media_files),
            "embedding_count": len(embedding_files),
            "omath_count": omath_count,
            "equation_numbers": ctx.eq_log,
            "table_keys_in_order": [k for k, _, _ in ctx.tbl_log],
            "figure_order": [f[0] for f in ctx.fig_log],
            "references_count": len(cite_reg.order),
            "reference_order_keys": cite_reg.order,
            "unresolved_placeholders": unresolved,
            "unresolved_ref_tokens": ref_tokens_unresolved,
            "abstract_ends_with_github": abs_end_ok,
            "template_residue_found": any(s in (full_w_text + hdr_all) for s in ["贾修一", "软件学报", "变分自编码器", "异构缺陷"]),
            "todo_highlight_count": full_w_text.count("【"),
        }
        check["pass_core_checks"] = (
            han_count >= 8500
            and tbl_count == len(ctx.tbl_log) + len(ctx.eq_log)
            and blip_count == len(ctx.image_map)
            and len(embedding_files) == 0
            and not unresolved
            and not ref_tokens_unresolved
            and abs_end_ok
            and not check["template_residue_found"]
        )

        (ROOT / "results/report_build_check.json").write_text(
            json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(check, ensure_ascii=False, indent=2))
        if not check["pass_core_checks"]:
            raise SystemExit("自检未通过，请检查上述指标！")


if __name__ == "__main__":
    main()
