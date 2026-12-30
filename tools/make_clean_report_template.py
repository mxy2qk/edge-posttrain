#!/usr/bin/env python3
"""make_clean_report_template.py —— 从模板 .docx 生成清理完范文残留的实训报告底稿 .docx

保留项：纸张开本、页边距、完整样式表 styles.xml、多级自动编号 numbering.xml（Heading1/2/3 的 numId=1，
        以及 References 的自动 [1] 编号 numId=14）、字体与主题设置。
清理项：原范文全部正文、3 张表、8 张插图引用、70 个 OLE 公式对象、29 条英文参考文献、4 位原作者简介、
        WPS 浮动框页眉中的“软件学报 / 贾修一 等”以及旧页脚文本框。
填充项：中文/英文标题、王正午、计算机技术相关占位、摘要（预留末尾 GitHub 链接位置）、关键词、章节骨架
        （使用 Heading1/Heading2 自动编号样式，不手敲序号）、参考文献与作者简介占位。

运行：在 edge-posttrain/ 下执行
    python tools/make_clean_report_template.py
"""
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = ROOT.parent
SRC_TEMPLATE = COURSE_DIR / "课程作业模板_可编辑版.docx"
OUT_DOCX = COURSE_DIR / "2026056321+计算机技术+王正午_报告底稿.docx"

GITHUB_URL = "https://github.com/mxy2qk/edge-posttrain"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def r(text: str, bold: bool = False, italic: bool = False, color: str | None = None) -> str:
    rpr = ""
    props = []
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    if color:
        props.append(f'<w:color w:val="{color}"/>')
    if props:
        rpr = "<w:rPr>" + "".join(props) + "</w:rPr>"
    # 保留空格
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def p_xml(text: str = "", style: str | None = "11", jc: str | None = None, hint_runs: list | None = None) -> str:
    ppr = ""
    inner = []
    if style:
        inner.append(f'<w:pStyle w:val="{style}"/>')
    if jc:
        inner.append(f'<w:jc w:val="{jc}"/>')
    if inner:
        ppr = "<w:pPr>" + "".join(inner) + "</w:pPr>"
    runs = "".join(hint_runs) if hint_runs is not None else (r(text) if text else "")
    return f"<w:p>{ppr}{runs}</w:p>"


def hint(text: str) -> str:
    return p_xml("", "11", hint_runs=[r("【待写提示（定稿前删除）：" + text + "】", color="808080")])


def build_body() -> str:
    els = []
    # ---- 前置部分 ----
    title_cn = "基于思维链蒸馏与自我强化的小模型农技后训练方法研究"
    els.append(p_xml(title_cn, "Subtitle", "center"))
    els.append(p_xml("王正午", "Style26", "center"))
    els.append(p_xml("1(【学校全称 计算机学院或对应学院】,【省份 城市  邮编】)", "Style27", "center"))
    els.append(p_xml("通讯作者: 王正午, E-mail: 【本人常用邮箱】", "Style27", "center"))
    els.append(p_xml("", "Style27"))

    abstract_cn = (
        "摘  要:\t【实验完成后填写：3~5 句话概括——农技小模型推理基础薄弱、直接输出短答案缺乏可解释推理链条；"
        "本文提出“思维链蒸馏冷启动 + 规则判分自我强化”的后训练方法，在同源问题与同源结论上与普通短答案微调对照，"
        "并验证后训练模型在 GGUF 量化后的精度—时延权衡；列出最核心的 2~3 个真实实验数字。注意：本摘要末尾必须附上开源代码网址，即："
        f"代码开源地址：{GITHUB_URL}】"
    )
    els.append(p_xml(abstract_cn, "Style34"))
    els.append(p_xml("关键词:\t大语言模型;思维链蒸馏;参数高效微调;模型量化;农业技术问答", "Style35"))
    els.append(p_xml("中图法分类号:\tTP18", "Title"))
    els.append(p_xml("", "DepartCorrespondhttp"))

    title_en = "Research on Post-Training of Small Language Models for Agricultural Technical Q&A via Chain-of-Thought Distillation and Self-Reinforcement"
    els.append(p_xml(title_en, "Title"))
    els.append(p_xml("WANG Zheng-Wu", "Name"))
    els.append(p_xml("1(College of 【School of Computer Science, University Name】, City Postcode, China)", "DepartCorrespondhttp"))
    abstract_en = (
        "Abstract:  【To be completed after experiments, corresponding to the Chinese abstract, keeping the GitHub URL at the end: "
        + GITHUB_URL + "】"
    )
    els.append(p_xml(abstract_en, "Abstract"))
    els.append(p_xml("Key words:  large language model; chain-of-thought distillation; parameter-efficient fine-tuning; model quantization; agricultural technical question answering", "Date"))

    # ---- 引言（不设标题、不编号） ----
    els.append(hint("引言第1段：背景与研究意义——基层农技服务对即时、准确、可解释的问答需求；云端大模型依赖网络/成本高的痛点，小模型本地化部署的意义（点明与大模型高度相关，服务 20% 相关性分）。"))
    els.append(hint("引言第2段：现有方法不足——小参数模型（1.5B）领域推理能力弱；普通短答案 SFT 只给结论导致模型缺乏推理链条与泛化；通用量化压缩又可能损害长链推理格式。"))
    els.append(hint("引言第3段：本文思路与贡献——明确提出 2~3 条贡献（①同源思维链蒸馏 SFT 对照方法；②规则判分引导的自我强化；③揭示不同后训练策略在量化下的鲁棒性差异并用领域校准补偿）。"))
    els.append(p_xml("本文其余部分组织如下：第 1 节介绍相关工作；第 2 节给出问题定义与预备知识；第 3 节详细阐述本文提出的后训练与量化适配方法；第 4 节介绍实验设置；第 5 节给出实验结果与分析；最后总结全文并展望后续工作。", "11"))

    # ---- 自动编号章节（用 Heading1/Heading2，Word 自动显示 1, 1.1 ...） ----
    sections = [
        ("相关工作", [
            ("参数高效微调与大模型后训练", "引用文件夹中唐岸达、林宙辰的 PEFT 综述，介绍 LoRA/QLoRA 原理与四大范式，重点说边缘适配。"),
            ("思维链蒸馏与基于可验证奖励的自我强化", "介绍 CoT 蒸馏、RFT/STaR 与 DPO，说明本文为什么选离线 RFT/DPO 而非重型 PPO。"),
            ("大模型量化压缩与端侧推理部署", "介绍 PTQ、GGUF、Q4_K_M 等量化格式，以及精度与推理延迟权衡。"),
        ]),
        ("问题定义与预备知识", [
            ("领域问答任务形式化", "给出输入问题 x、参考依据 c、思维链 r、最终答案 a 的符号定义与自回归概率公式。"),
            ("LoRA 与 QLoRA 基础", "给出低秩矩阵分解公式与 4bit NF4 冻结基座 + 16bit LoRA 适配器说明。"),
        ]),
        ("本文方法", [
            ("整体技术路线概述", "放一张自绘的框架流程图（图1：语料隔离→教师出题与三标签标注→同源派生 SFT 对照→自我强化→GGUF 量化评测），图题放图下。"),
            ("防泄露的语料隔离与教师思维链数据构建", "写清整篇文档级隔离 + 按作物分层抽样策略、三标签（推理过程/最终答案/评分要点）设计与评分要点隔离机制、同源短答案抽取保证公平对照。"),
            ("只监督回答的思维链蒸馏冷启动", "给出 -100 掩码交叉熵 SFT 损失函数公式与训练配置。"),
            ("基于规则判分器的自我强化", "写规则判分器组成（要点覆盖、数值容差 ±3%、格式检查）以及 RFT 筛选目标（或 DPO 损失公式）。"),
            ("面向边缘部署的模型量化与领域校准", "说明 LoRA 先 FP16 合并再量化的原因，给出量化重构误差及 imatrix 领域校准思想。"),
        ]),
        ("实验设置", [
            ("数据集构建与统计", "写真实采集来源（中国农业农村信息网农事指导与作物病虫害栏目，N 篇文章、总字数），列出语料主题分布表（表1），说明 train/val/test 文档级隔离篇数与题目数。"),
            ("对比基线与评价指标", "列出 M0 零样本、M0 Few-shot、M_sft、M1、M2 等基线；说明要点命中率、软覆盖率、数值召回率、Bigram-F1、截断率、端到端耗时，并报告人工盲评一致性校验结果。"),
            ("实现细节与超参数", "列出 Qwen2.5-1.5B-Instruct、QLoRA r=16 alpha=32 lr=2e-4 epochs 等超参数表（表2），说明 RTX 3060 6GB 实验环境。"),
        ]),
        ("实验结果与分析", [
            ("后训练主对比实验", "放 M0 / M0 Few-shot / M_sft / M1 / M2 主对比表与递进柱状图，结合训练/验证 Loss 曲线分析（严禁编造数字，只填 results 汇总值）。"),
            ("消融与超参数敏感性分析", "放数据规模、训练轮数或 RFT 采样数 K 等消融表与曲线。"),
            ("后训练策略与量化位宽交叉实验", "放不同后训练模型在 FP16/Q8_0/Q4_K_M/Q4_0 下精度变化表，分析谁更抗量化。"),
            ("领域校准量化与边缘端效率分析", "放 RTN 与 imatrix 对比，以及 GPU/纯 CPU 下体积、显存/内存、tokens/s 与端到端答题耗时表，分析 CoT 长度对总时延的影响。"),
            ("鲁棒性测试与典型案例分析", "放同义改写/噪声扰动衰减结果，选 3~4 个真实模型预测案例对比 M0 与 M1/M2 的推理过程。"),
        ]),
    ]
    for h1, subs in sections:
        els.append(p_xml(h1, "Heading1"))
        for h2, tip in subs:
            els.append(p_xml(h2, "Heading2"))
            els.append(hint(tip))

    # ---- 总结（用 Heading1，标题写“总  结”会自动带序号，若想去掉序号可在 Word 右键“取消编号”，模板范文是带或不带均可，这里保留 Heading1 样式） ----
    els.append(p_xml("总结与展望", "Heading1"))
    els.append(hint("总结全文 2~3 条核心发现（对应实验真实结果），并写 1 段局限性（如闭卷小模型知识容量上限、领域规则判分器对开放题的限制）与展望（多模态病虫害图像结合、端侧更大模型）。"))

    # ---- References（样式 Reference + TextofReference1 自动 [1] 编号） ----
    els.append(p_xml("References", "Reference"))
    els.append(p_xml("【在此插入参考文献，样式选 Text of Reference 1，会自动生成 [1]、[2]…；建议 20~30 篇真实文献：LoRA/QLoRA 原论文、STaR/RFT、DPO、DeepSeek-R1、CoT (Wei et al.)、GGUF/llama.cpp、GPTQ、唐岸达等 PEFT 综述等。例如首条示例可保留后自行核对补充：】Hu E J, Shen Y, Wallis P, et al. LoRA: Low-rank adaptation of large language models. In: Proc. of the Int’l Conf. on Learning Representations. 2022.", "TextofReference1"))

    els.append(p_xml("附中文参考文献", "Style41"))
    els.append(p_xml("若正文中引用了中文文献（如唐岸达, 林宙辰. 大模型参数高效微调方法综述: 技术、趋势与挑战. 自动化学报, 2026, 52(8): 1520−1556），在此处按模板对应编号附中文原文对照格式。", "Textof"))

    els.append(p_xml("作者简介", "Textof"))
    els.append(p_xml("王正午, 硕士生（或按本人实际学历身份填写，如“硕士研究生在读”）, 主要研究领域为人工智能、大模型微调与农业信息技术。", "Textof"))

    return "".join(els)


def make_header(text: str, align: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:hdr xmlns:w="{W_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<w:p><w:pPr><w:pStyle w:val="Header"/>'
        f'<w:jc w:val="{align}"/>'
        '<w:pBdr><w:bottom w:val="single" w:sz="4" w:space="1" w:color="auto"/></w:pBdr>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="18"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="18"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p></w:hdr>'
    )


def make_footer_page() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{W_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<w:p><w:pPr><w:pStyle w:val="Footer"/><w:jc w:val="center"/>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
        "</w:p></w:ftr>"
    )


def main():
    with zipfile.ZipFile(SRC_TEMPLATE, "r") as zin:
        names = zin.namelist()
        doc_xml = zin.read("word/document.xml").decode("utf-8")
        rels_xml = zin.read("word/_rels/document.xml.rels").decode("utf-8")

        # 1. 替换 body 内容但保留原 sectPr（页面尺寸/页边距/页眉页脚引用），并去掉首页不同页眉以保证页眉统一
        sect_start = doc_xml.rfind("<w:sectPr")
        sect_end = doc_xml.find("</w:sectPr>", sect_start) + len("</w:sectPr>")
        orig_sect = doc_xml[sect_start:sect_end]
        orig_sect = re.sub(r'<w:titlePg[^>]*/>', "", orig_sect)
        # 去掉旧的 first 页眉页脚引用，让首页也用干净的 default 页眉页脚
        orig_sect = re.sub(r'<w:headerReference[^>]*w:type="first"[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:footerReference[^>]*w:type="first"[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:headerReference[^>]*w:type="even"[^>]*/>', "", orig_sect)
        orig_sect = re.sub(r'<w:footerReference[^>]*w:type="even"[^>]*/>', "", orig_sect)

        new_doc = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{W_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<w:body>{build_body()}{orig_sect}</w:body></w:document>"
        )

        # 2. 清理 document.xml.rels 与 [Content_Types].xml 中指向已删除图片/公式的声明（避免 Word 报“文件内容有问题”）
        rels_clean = re.sub(
            r'<Relationship\b[^>]*Type="[^"]*/(?:image|oleObject|package)"[^>]*/>',
            "",
            rels_xml,
        )
        ct_clean = zin.read("[Content_Types].xml").decode("utf-8")
        ct_clean = re.sub(
            r'<Override\b[^>]*PartName="/word/(?:embeddings|media)/[^"]*"[^>]*/>',
            "",
            ct_clean,
        )

        # 3. 重写页眉页脚
        hdr_default = make_header("大模型原理与应用课程实训报告", "center")
        hdr_even = make_header("王正午：思维链蒸馏与自我强化的小模型农技后训练", "center")
        ftr_clean = make_footer_page()

        # 4. 写新 zip：跳过所有 embeddings、media、旧 header/footer
        with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for n in names:
                if n.startswith("word/embeddings/") or n.startswith("word/media/"):
                    continue
                if re.match(r"word/header\d+\.xml$", n):
                    if n == "word/header1.xml":
                        zout.writestr(n, hdr_even)
                    elif n == "word/header2.xml":
                        zout.writestr(n, hdr_default)
                    else:
                        zout.writestr(n, hdr_default)
                    continue
                if re.match(r"word/footer\d+\.xml$", n):
                    zout.writestr(n, ftr_clean)
                    continue
                if n == "word/document.xml":
                    zout.writestr(n, new_doc)
                    continue
                if n == "word/_rels/document.xml.rels":
                    zout.writestr(n, rels_clean)
                    continue
                if n == "[Content_Types].xml":
                    zout.writestr(n, ct_clean)
                    continue
                zout.writestr(n, zin.read(n))

    # 简单验证 zip 可正常读取且 XML 良构
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(OUT_DOCX) as zf:
        assert zf.testzip() is None
        ET.fromstring(zf.read("word/document.xml"))
        ET.fromstring(zf.read("word/styles.xml"))
        all_txt = zf.read("word/document.xml").decode("utf-8") + "".join(
            zf.read(n).decode("utf-8") for n in zf.namelist() if n.startswith("word/header")
        )
        assert "贾修一" not in all_txt
        assert "软件学报" not in all_txt
        assert "变分自编码器" not in all_txt

    print(f"已生成清理后的实训报告底稿：{OUT_DOCX}")
    print(f"文件大小：{OUT_DOCX.stat().st_size / 1024:.1f} KB（原模板 2.5 MB，已剔除全部旧图片与公式对象）")


if __name__ == "__main__":
    main()
