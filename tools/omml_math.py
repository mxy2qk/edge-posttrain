# -*- coding: utf-8 -*-
"""omml_math.py —— 生成符合 Word OMML 规范的块级公式与行内数学构件

关键规范：
  - 公式内部所有可见字符必须包在 <m:r><m:t>...</m:t></m:r> 中，不能裸写文本节点；
  - 使用 <m:oMathPara> 使公式成为“显示型公式”，让 ∑/∏ 的上下限自动显示在符号正上方和正下方；
  - 编号通过外层三列无边框表格实现：左窄空列、中列公式居中、右列 (N) 右对齐；
  - 特殊符号（如 y_{<t}）中的 < 、 > 、 & 必须 XML 转义。
"""
from xml.sax.saxutils import escape as _esc

MATH_RPR = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="19"/></w:rPr>'


def mr(text):
    return f'<m:r>{MATH_RPR}<m:t xml:space="preserve">{_esc(str(text))}</m:t></m:r>'


def mr_nor(text):
    """正体（非斜体）函数名/文字，如 log、min、count"""
    return f'<m:r><m:rPr><m:nor/></m:rPr>{MATH_RPR}<m:t xml:space="preserve">{_esc(str(text))}</m:t></m:r>'


def msub(base, sub_):
    return f'<m:sSub><m:e>{base}</m:e><m:sub>{sub_}</m:sub></m:sSub>'


def msup(base, sup_):
    return f'<m:sSup><m:e>{base}</m:e><m:sup>{sup_}</m:sup></m:sSup>'


def msubsup(base, sub_, sup_):
    return f'<m:sSubSup><m:e>{base}</m:e><m:sub>{sub_}</m:sub><m:sup>{sup_}</m:sup></m:sSubSup>'


def mfrac(num, den):
    return f'<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>'


def mdelim(inner, beg="(", end=")"):
    pr = ""
    if beg != "(" or end != ")":
        pr = f'<m:dPr><m:begChr m:val="{_esc(beg)}"/><m:endChr m:val="{_esc(end)}"/></m:dPr>'
    return f"<m:d>{pr}<m:e>{inner}</m:e></m:d>"


def mnary(op, sub_, sup_, body):
    pr = [f'<m:chr m:val="{_esc(op)}"/>', '<m:limLoc m:val="undOvr"/>']
    if not sup_:
        pr.append('<m:supHide m:val="1"/>')
    if not sub_:
        pr.append('<m:subHide m:val="1"/>')
    sub_xml = sub_ if sub_ else ""
    sup_xml = sup_ if sup_ else ""
    return f'<m:nary><m:naryPr>{"".join(pr)}</m:naryPr><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{body}</m:e></m:nary>'


def mbar(inner):
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{inner}</m:e></m:bar>'


def mrad(inner):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg></m:deg><m:e>{inner}</m:e></m:rad>'


def equation_block(inner_xml: str, num: int, total_width_dxa: int = 8796) -> str:
    """生成块级公式 + 右侧编号 (N) 的三列无边框表格（公式在第 2 列居中）"""
    col_w = [700, total_width_dxa - 1400, 700]
    tblpr = (
        f'<w:tblPr><w:tblW w:w="{total_width_dxa}" w:type="dxa"/><w:jc w:val="center"/>'
        '<w:tblBorders>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
        '<w:tblCellMar><w:top w:w="30" w:type="dxa"/><w:left w:w="0" w:type="dxa"/>'
        '<w:bottom w:w="30" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
        '</w:tblPr>'
    )
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_w) + "</w:tblGrid>"

    def cell(w, content_xml, align, is_math=False):
        ppr = (
            f'<w:pPr><w:pStyle w:val="BodyText"/>'
            '<w:spacing w:before="40" w:after="40" w:line="276" w:lineRule="auto"/>'
            '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:right="0"/>'
            f'<w:jc w:val="{align}"/></w:pPr>'
        )
        if is_math:
            # Word 在表格单元格内的标准公式写法：<w:p> 内直接包含 <m:oMath>，上下限由 m:naryPr 的 limLoc=undOvr 控制
            body = f'<w:p>{ppr}<m:oMath>{content_xml}</m:oMath></w:p>'
        else:
            body = f'<w:p>{ppr}{content_xml}</w:p>'
        return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{body}</w:tc>'

    num_run = f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:t>({num})</w:t></w:r>'
    tr = (
        '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
        + cell(col_w[0], "", "center")
        + cell(col_w[1], inner_xml, "center", is_math=True)
        + cell(col_w[2], num_run, "right")
        + "</w:tr>"
    )
    # 表格后紧跟一个很小的空段，避免与下一段粘连
    spacer = (
        '<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:spacing w:before="0" w:after="0" w:line="40" w:lineRule="exact"/>'
        '<w:ind w:firstLineChars="0" w:firstLine="0"/></w:pPr></w:p>'
    )
    return f"<w:tbl>{tblpr}{grid}{tr}</w:tbl>{spacer}"
