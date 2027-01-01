#!/usr/bin/env python3
"""verify_docx_word.py —— 用 Word 自身 COM 接口打开最终 docx，读取真实字数统计并导出预览 PDF

安全约束：
  - 只通过本次创建的 Word.Application COM 实例调用 $word.Quit() 关闭它自己；
  - 绝不使用 taskkill 按进程名强杀系统中的 Word（避免影响用户正在编辑的 Word 文档）。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = ROOT.parent

PS_CODE = r"""
param([string]$InDocx, [string]$OutPdf)
$word = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($InDocx, $false, $true)
    $pages = $doc.ComputeStatistics(2)
    $words = $doc.ComputeStatistics(0)
    $chars = $doc.ComputeStatistics(3)
    $charsNoSpace = $doc.ComputeStatistics(5)
    $doc.ExportAsFixedFormat($OutPdf, 17)
    $doc.Close(0)
    Write-Output "WORD_OK pages=$pages words=$words chars=$chars charsNoSpace=$charsNoSpace"
} catch {
    Write-Output "WORD_ERR: $($_.Exception.Message)"
} finally {
    if ($word -ne $null) {
        try { $word.Quit() } catch {}
    }
}
"""


def main():
    docx = (COURSE_DIR / "2026056321+计算机技术+王正午.docx").resolve()
    pdf = (ROOT / "results" / "report_preview_final.pdf").resolve()
    ps_file = ROOT / "results" / "_open_check.ps1"
    ps_file.write_text(PS_CODE, encoding="utf-8")
    proc = subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file), str(docx), str(pdf)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        out, _ = proc.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        proc.terminate()  # 仅终止本次启动的 PowerShell 句柄，不碰系统其他进程
        out = "TIMEOUT: PowerShell 90 秒未完成"
    print(out.strip())

    try:
        import pymupdf
    except ImportError:
        print("pymupdf 未安装，跳过渲染")
        return
    if not pdf.exists():
        return
    doc = pymupdf.open(str(pdf))
    out_dir = ROOT / "results" / "_preview_pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [0]
    for i, page in enumerate(doc):
        t = page.get_text()
        if any(k in t for k in ["量化前后各版本模型的教师裁判打分", "CPU(llama.cpp)与 GPU(PyTorch FP16)推理速度对比", "附中文参考文献", "作者简介"]):
            targets.append(i)
    targets.append(len(doc) - 1)
    saved = []
    for i in sorted(set(x for x in targets if 0 <= x < len(doc))):
        p = out_dir / f"page_{i+1:02d}.png"
        doc[i].get_pixmap(dpi=110).save(str(p))
        saved.append(str(p.name))
    print(f"PDF total pages: {len(doc)}; rendered: {saved}")


if __name__ == "__main__":
    main()
