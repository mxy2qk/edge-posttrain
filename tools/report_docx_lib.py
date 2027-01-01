#!/usr/bin/env python3
"""report_docx_lib.py —— 直接操作 OOXML 生成符合课程模板的 .docx 报告组件

不依赖 python-docx（虚拟环境未安装），直接生成标准 WordprocessingML：
  - 段落样式沿用模板 styles.xml 中的 styleId（样式1=11，BodyText，Heading1/2，Subtitle，Style26/27/34/35，Title，Name，Abstract，Date，Reference，TextofReference1，Style41，Textof 等）；
  - 公式使用原生 OMML（<m:oMath>），Word 打开后可编辑，不是图片；
  - 表格使用三线表（顶线 1.5pt、表头下线 0.75pt、底线 1.5pt，无竖线），表题在表上居中；
  - 图题在图下居中（BodyText 样式居中，首行缩进为 0，与模板图题一致）。
"""
import math
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"

DOC_XMLNS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)

# 页面正文可用宽度（来自 sectPr：pgW=10440, left=822, right=822）
TEXT_WIDTH_DXA = 10440 - 822 - 822  # 8796


# ---------------- 基础 run / 段落 ----------------

def r_xml(text, bold=False, italic=False, sup=False, sub=False, color=None, east_asia=None, sz=None, highlight=None):
    props = []
    if east_asia:
        props.append(f'<w:rFonts w:eastAsia="{east_asia}" w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>')
    if bold:
        props.append("<w:b/><w:bCs/>")
    if italic:
        props.append("<w:i/><w:iCs/>")
    if color:
        props.append(f'<w:color w:val="{color}"/>')
    if sz:
        props.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
    if highlight:
        props.append(f'<w:highlight w:val="{highlight}"/>')
    if sup:
        props.append('<w:vertAlign w:val="superscript"/>')
    if sub:
        props.append('<w:vertAlign w:val="subscript"/>')
    rpr = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def body_runs(text, cite_formatter=None):
    """把含 [ref:key1,key2] 标记的文本转成 run XML；cite_formatter(keys_str)->list_of_cite_nums

    引用在正文中按上标 [n] 排版（与模板一致）。若 highlight 标记为 {{TODO:...}} 则黄色底纹高亮。
    """
    parts = re.split(r"(\[ref:[^\]]+\]|\{\{TODO:[^}]+\}\})", text)
    out = []
    for part in parts:
        if not part:
            continue
        if part.startswith("[ref:") and part.endswith("]"):
            keys_str = part[5:-1]
            nums = cite_formatter(keys_str) if cite_formatter else []
            if nums:
                out.append(r_xml(format_cite_nums(nums), sup=True))
        elif part.startswith("{{TODO:") and part.endswith("}}"):
            label = part[7:-2]
            out.append(r_xml(f"【{label}】", color="C00000", highlight="yellow", bold=True))
        else:
            out.append(r_xml(part))
    return "".join(out)


def format_cite_nums(nums):
    nums = sorted(set(nums))
    # 连续区间压缩为 [1-3]，非连续用逗号 [1,4]
    ranges = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append((start, prev))
            start = prev = n
    ranges.append((start, prev))
    s = ",".join(f"{a}-{b}" if b > a + 1 else (f"{a},{b}" if b == a + 1 else f"{a}") for a, b in ranges)
    return f"[{s}]"


def p_xml(text="", style="11", jc=None, first_line_chars=None, before=None, after=None,
          line=None, bold=False, sz=None, color=None, cite_formatter=None, keep_next=False):
    ppr_items = []
    if style:
        ppr_items.append(f'<w:pStyle w:val="{style}"/>')
    if keep_next:
        ppr_items.append("<w:keepNext/>")
    if before is not None or after is not None or line is not None:
        attrs = ""
        if before is not None:
            attrs += f' w:before="{before}"'
        if after is not None:
            attrs += f' w:after="{after}"'
        if line is not None:
            attrs += f' w:line="{line}" w:lineRule="auto"'
        ppr_items.append(f"<w:spacing{attrs}/>")
    if style in ("Heading1", "Heading2", "Heading3"):
        ppr_items.append('<w:ind w:left="0" w:firstLineChars="0" w:firstLine="0" w:hanging="0"/>')
    elif first_line_chars is not None:
        dxa = int(first_line_chars * 180) if first_line_chars else 0
        ppr_items.append(f'<w:ind w:firstLineChars="{int(first_line_chars * 100)}" w:firstLine="{dxa}" w:left="0" w:leftChars="0" w:right="0" w:rightChars="0"/>')
    if jc:
        ppr_items.append(f'<w:jc w:val="{jc}"/>')
    ppr = f"<w:pPr>{''.join(ppr_items)}</w:pPr>" if ppr_items else ""
    runs = body_runs(text, cite_formatter=cite_formatter) if text else ""
    return f"<w:p>{ppr}{runs}</w:p>"


def heading1(text):
    # 与模板 Heading1 段落一致：w:pStyle Heading1，不手敲编号，由 numId=1 自动编号
    return (
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:ind w:left="0" w:firstLineChars="0" w:firstLine="0" w:hanging="0"/></w:pPr>'
        f"{r_xml(text)}</w:p>"
    )


def heading2(text):
    return (
        f'<w:p><w:pPr><w:pStyle w:val="Heading2"/><w:ind w:left="0" w:firstLineChars="0" w:firstLine="0" w:hanging="0"/></w:pPr>'
        f"{r_xml(text)}</w:p>"
    )


def heading3(text):
    return (
        f'<w:p><w:pPr><w:pStyle w:val="Heading3"/><w:ind w:left="0" w:firstLineChars="0" w:firstLine="0" w:hanging="0"/></w:pPr>'
        f"{r_xml(text)}</w:p>"
    )


# ---------------- 原生 OMML 公式（构造器） ----------------

class F:
    """轻量 OMML 公式构造器，直接产出 <m:...> XML 片段"""

    @staticmethod
    def esc(s):
        return escape(str(s))

    def text(self, s, nor=False):
        rpr = "<m:rPr><m:nor/></m:rPr>" if nor else ""
        wrpr = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="18"/></w:rPr>'
        return f'<m:r>{rpr}{wrpr}<m:t xml:space="preserve">{self.esc(s)}</m:t></m:r>'

    def frac(self, num, den):
        return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"

    def sup(self, base, sup_):
        return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup_}</m:sup></m:sSup>"

    def sub(self, base, sub_):
        return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub_}</m:sub></m:sSub>"

    def subsup(self, base, sub_, sup_):
        return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub_}</m:sub><m:sup>{sup_}</m:sup></m:sSubSup>"

    def delim(self, inner, beg="(", end=")"):
        pr = f'<m:dPr><m:begChr m:val="{self.esc(beg)}"/><m:endChr m:val="{self.esc(end)}"/></m:dPr>'
        return f"<m:d>{pr}<m:e>{inner}</m:e></m:d>"

    def nary(self, op, sub_, sup_, body):
        pr = f'<m:naryPr><m:chr m:val="{self.esc(op)}"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        return f"<m:nary>{pr}<m:sub>{sub_}</m:sub><m:sup>{sup_}</m:sup><m:e>{body}</m:e></m:nary>"

    def eq(self, inner_xml, num):
        """公式段落：居中制表位 4400 + 右对齐制表位 8790，公式居中、右侧 (N) 编号"""
        ppr = (
            '<w:pPr><w:pStyle w:val="BodyText"/>'
            '<w:tabs><w:tab w:val="center" w:pos="4400"/><w:tab w:val="right" w:pos="8790"/></w:tabs>'
            '<w:spacing w:before="80" w:after="80" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
            "</w:pPr>"
        )
        r_tab = '<w:r><w:tab/></w:r>'
        r_num = f'<w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>({num})</w:t></w:r>'
        om = f'<m:oMath>{inner_xml}</m:oMath>'
        return f"<w:p>{ppr}{r_tab}{om}{r_tab}{r_num}</w:p>"


# ---------------- 三线表 ----------------

def tbl_xml(headers, rows, col_widths=None, caption=None, note=None, font_sz=15, align_cols=None):
    """生成表题（表上方居中黑体）+ 三线表 + 可选表注"""
    els = []
    if caption:
        cap_ppr = (
            '<w:pPr><w:pStyle w:val="BodyText"/><w:keepNext/>'
            '<w:spacing w:before="160" w:after="60"/>'
            '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
            '<w:jc w:val="center"/></w:pPr>'
        )
        # 图/表题标签黑体加粗数字：整体使用宋体，前部“表N”加粗
        m = re.match(r"^(表\s*\d+)\s+(.*)$", caption)
        if m:
            runs = (
                r_xml(m.group(1) + "  ", bold=True, east_asia="黑体", sz=18)
                + r_xml(m.group(2), bold=False, sz=18)
            )
        else:
            runs = r_xml(caption, sz=18)
        els.append(f"<w:p>{cap_ppr}{runs}</w:p>")

    ncol = len(headers)
    if col_widths is None:
        w0 = TEXT_WIDTH_DXA // ncol
        col_widths = [w0] * (ncol - 1) + [TEXT_WIDTH_DXA - w0 * (ncol - 1)]
    else:
        total = sum(col_widths)
        scale = TEXT_WIDTH_DXA / total
        scaled = [int(w * scale) for w in col_widths]
        scaled[-1] += TEXT_WIDTH_DXA - sum(scaled)
        col_widths = scaled

    tblpr = (
        f'<w:tblPr><w:tblW w:w="{TEXT_WIDTH_DXA}" w:type="dxa"/><w:jc w:val="center"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
        '<w:tblCellMar><w:top w:w="20" w:type="dxa"/><w:left w:w="45" w:type="dxa"/>'
        '<w:bottom w:w="20" w:type="dxa"/><w:right w:w="45" w:type="dxa"/></w:tblCellMar>'
        '</w:tblPr>'
    )
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths) + "</w:tblGrid>"

    def make_row(cells, is_header=False, is_last=False):
        trpr = "<w:trPr>" + ("<w:tblHeader/>" if is_header else "") + "<w:cantSplit/></w:trPr>"
        tcs = []
        for ci, val in enumerate(cells):
            borders = []
            if is_header:
                borders.append('<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>')
            if is_last:
                borders.append('<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>')
            bxml = f"<w:tcBorders>{''.join(borders)}</w:tcBorders>" if borders else ""
            tcpr = f'<w:tcPr><w:tcW w:w="{col_widths[ci]}" w:type="dxa"/>{bxml}<w:vAlign w:val="center"/></w:tcPr>'
            jcv = "center"
            if align_cols and ci < len(align_cols) and align_cols[ci]:
                jcv = align_cols[ci]
            ppr = (
                f'<w:pPr><w:pStyle w:val="BodyText"/>'
                '<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>'
                '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
                f'<w:jc w:val="{jcv}"/></w:pPr>'
            )
            runs = r_xml(str(val), bold=is_header, sz=font_sz)
            tcs.append(f"<w:tc>{tcpr}<w:p>{ppr}{runs}</w:p></w:tc>")
        return f"<w:tr>{trpr}{''.join(tcs)}</w:tr>"

    trs = [make_row(headers, is_header=True, is_last=(len(rows) == 0))]
    for i, row in enumerate(rows):
        trs.append(make_row(row, is_header=False, is_last=(i == len(rows) - 1)))

    els.append(f"<w:tbl>{tblpr}{grid}{''.join(trs)}</w:tbl>")
    # Word 表格后需要一个段落（避免两个表格粘连）；若有表注则输出表注段，否则空段
    if note:
        ppr_clean = ('<w:pPr><w:pStyle w:val="BodyText"/>'
                     '<w:spacing w:before="30" w:after="120" w:line="240" w:lineRule="auto"/>'
                     '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
                     '<w:jc w:val="left"/></w:pPr>')
        els.append(f'<w:p>{ppr_clean}<w:r><w:rPr><w:sz w:val="15"/><w:szCs w:val="15"/></w:rPr><w:t xml:space="preserve">{escape(note)}</w:t></w:r></w:p>')
    else:
        els.append('<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:spacing w:before="0" w:after="60"/>'
                   '<w:ind w:firstLineChars="0" w:firstLine="0"/></w:pPr></w:p>')
    return "".join(els)


# ---------------- 图片 ----------------

def png_size(path):
    with open(path, "rb") as f:
        sig = f.read(24)
    if sig[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    w, h = struct.unpack(">II", sig[16:24])
    return w, h


def figure_xml(image_path, rid, docpr_id, caption, width_dxa=8400, cite_formatter=None):
    w_px, h_px = png_size(image_path)
    cx = int(width_dxa * 635)  # 1 twip = 635 EMU
    cy = int(cx * h_px / w_px)
    # 若高度过高（超过页面正文高度 14740-793-1247=12700 twips 的 65%），按比例缩小
    max_cy = int(8200 * 635)
    if cy > max_cy:
        scale = max_cy / cy
        cy = int(cy * scale)
        cx = int(cx * scale)

    ppr = (
        '<w:pPr><w:pStyle w:val="BodyText"/><w:keepNext/>'
        '<w:spacing w:before="120" w:after="0"/>'
        '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
        '<w:jc w:val="center"/></w:pPr>'
    )
    drawing = (
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>'
        f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="image{docpr_id}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
    )
    els = [f"<w:p>{ppr}{drawing}</w:p>"]

    cap_ppr = (
        '<w:pPr><w:pStyle w:val="BodyText"/>'
        '<w:spacing w:before="40" w:after="140"/>'
        '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
        '<w:jc w:val="center"/></w:pPr>'
    )
    m = re.match(r"^(图\s*\d+)\s+(.*)$", caption)
    if m:
        runs = r_xml(m.group(1) + "  ", bold=True, sz=18) + body_runs(m.group(2), cite_formatter=cite_formatter)
        # 图题中的中文 9pt 正文字号，不加粗标题内容
        runs = r_xml(m.group(1) + "  ", sz=18) + body_runs(m.group(2), cite_formatter=cite_formatter)
    else:
        runs = body_runs(caption, cite_formatter=cite_formatter)
    els.append(f"<w:p>{cap_ppr}{runs}</w:p>")
    return "".join(els)


# ---------------- 页眉页脚 ----------------

def make_header(text, align="center"):
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:hdr xmlns:w="{W_NS}" xmlns:r="{R_NS}">'
        f'<w:p><w:pPr><w:pStyle w:val="HeaderandFooter"/>'
        '<w:pBdr><w:bottom w:val="single" w:sz="4" w:space="1" w:color="auto"/></w:pBdr>'
        f'<w:jc w:val="{align}"/>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="16"/></w:rPr></w:pPr>'
        f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="16"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:hdr>'
    )


def make_footer_page():
    rpr = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr>'
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{W_NS}" xmlns:r="{R_NS}">'
        '<w:p><w:pPr><w:pStyle w:val="Footer"/><w:jc w:val="center"/>' + rpr + "</w:pPr>"
        f'<w:r>{rpr}<w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r>{rpr}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        f'<w:r>{rpr}<w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r>{rpr}<w:t>1</w:t></w:r>'
        f'<w:r>{rpr}<w:fldChar w:fldCharType="end"/></w:r>'
        "</w:p></w:ftr>"
    )


# ---------------- 引用登记器 ----------------

class CitationRegistry:
    """按正文首次出现顺序为文献分配 [1]..[N] 编号"""

    def __init__(self, entries: dict):
        self.entries = entries  # key -> {"en": str, "zh": str|None}
        self.order = []

    def cite(self, keys_str: str):
        nums = []
        for k in [x.strip() for x in keys_str.split(",") if x.strip()]:
            if k not in self.entries:
                raise KeyError(f"未定义参考文献键: {k}")
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return nums

    def ref_number(self, key):
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1


# ---------------- 打包 ----------------

def build_docx(src_template: Path, out_docx: Path, body_elements: list, image_map: dict, header_text: str, cite_reg: CitationRegistry):
    """image_map: rid -> Path(png)；自动在 document.xml.rels 中注册 image 关系"""
    with zipfile.ZipFile(src_template, "r") as zin:
        names = zin.namelist()
        doc_xml_orig = zin.read("word/document.xml").decode("utf-8")
        rels_xml = zin.read("word/_rels/document.xml.rels").decode("utf-8")
        ct_xml = zin.read("[Content_Types].xml").decode("utf-8")
        settings_xml = zin.read("word/settings.xml").decode("utf-8")
        # 清理模板自带的自动断字/镜像边距/奇偶页不同页眉设置：这些设置会导致 Word 打开本文档时长时间排版卡死
        settings_xml = re.sub(r'<w:autoHyphenation[^>]*/>', '<w:autoHyphenation w:val="false"/>', settings_xml)
        settings_xml = re.sub(r'<w:hyphenationZone[^>]*/>', "", settings_xml)
        settings_xml = re.sub(r'<w:mirrorMargins[^>]*/>', "", settings_xml)
        settings_xml = re.sub(r'<w:evenAndOddHeaders[^>]*/>', "", settings_xml)

        sect_start = doc_xml_orig.rfind("<w:sectPr")
        sect_end = doc_xml_orig.find("</w:sectPr>", sect_start) + len("</w:sectPr>")
        orig_sect = doc_xml_orig[sect_start:sect_end]
        # 清理首页/奇偶页页眉引用，保留 default；页码从 1 开始
        orig_sect = re.sub(r'<w:titlePg[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:headerReference[^>]*w:type="(?:first|even)"[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:footerReference[^>]*w:type="(?:first|even)"[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:pgNumType[^>]*/>', '<w:pgNumType w:start="1" w:fmt="decimal"/>', orig_sect)
        # 把 default header/footer 指向固定的 rId151(header2)/rId154(footer2)，我们将在 zip 中重写它们
        orig_sect = re.sub(r'(<w:headerReference w:type="default" r:id=")[^"]+(")', r'\g<1>rId151\g<2>', orig_sect)
        orig_sect = re.sub(r'(<w:footerReference w:type="default" r:id=")[^"]+(")', r'\g<1>rId154\g<2>', orig_sect)
        # 镜像页边距在 settings.xml 里开启了（w:mirrorMargins），保留即可（内外边距相同 822）
        # 页面布局去掉 docGrid 的 linePitch 吸附对公式的影响：保留原 docGrid 不动以尊重模板

        new_doc = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document {DOC_XMLNS}>'
            f"<w:body>{''.join(body_elements)}{orig_sect}</w:body></w:document>"
        )

        # 清理 rels 中已有 image 关系，添加新图片关系
        rels_clean = re.sub(r'<Relationship\b[^>]*Type="[^"]*/image"[^>]*/>', "", rels_xml)
        img_rels = []
        for rid, img_path in image_map.items():
            target = f"media/{Path(img_path).name}"
            img_rels.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
            )
        rels_new = rels_clean.replace("</Relationships>", "".join(img_rels) + "</Relationships>")

        ct_clean = ct_xml
        ct_clean = re.sub(r'<Override\b[^>]*PartName="/word/(?:embeddings|media)/[^"]*"[^>]*/>', "", ct_clean)
        if 'Extension="png"' not in ct_clean:
            ct_clean = ct_clean.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)

        hdr_xml = make_header(header_text, "center")
        ftr_xml = make_footer_page()

        with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            written = set()
            for n in names:
                if n.startswith("word/embeddings/") or n.startswith("word/media/"):
                    continue
                if re.match(r"word/header\d+\.xml$", n):
                    zout.writestr(n, hdr_xml)
                    written.add(n)
                    continue
                if re.match(r"word/footer\d+\.xml$", n):
                    zout.writestr(n, ftr_xml)
                    written.add(n)
                    continue
                if n == "word/document.xml":
                    zout.writestr(n, new_doc)
                    written.add(n)
                    continue
                if n == "word/_rels/document.xml.rels":
                    zout.writestr(n, rels_new)
                    written.add(n)
                    continue
                if n == "[Content_Types].xml":
                    zout.writestr(n, ct_clean)
                    written.add(n)
                    continue
                if n == "word/settings.xml":
                    zout.writestr(n, settings_xml)
                    written.add(n)
                    continue
                zout.writestr(n, zin.read(n))
                written.add(n)

            # 写入新图片
            for rid, img_path in image_map.items():
                arc = f"word/media/{Path(img_path).name}"
                if arc not in written:
                    zout.writestr(arc, Path(img_path).read_bytes())
                    written.add(arc)
