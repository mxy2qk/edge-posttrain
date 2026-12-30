#!/usr/bin/env python3
"""fetch_agri_corpus.py —— 从中国农业农村信息网（agri.cn）采集官方农作物栽培与植保技术文章

数据来源（均为农业农村部信息中心主办的公开权威技术资料）：
  1. 农事指导栏目 http://www.agri.cn/sc/nszd/  （农技指导意见、技术明白纸、田间管理要点）
  2. 作物病虫害栏目 http://www.agri.cn/sc/zxjc/zwbch/ （全国农技推广中心病虫害监测与防控技术意见）

输出：
  - data/raw_docs_official/<id>.txt   : 纯文本正文（供 00_prepare_corpus.py 读取）
  - data/raw_docs_official_meta.json  : 每篇文章的标题、URL、发布单位、日期、正文字数、SHA256 哈希
  - data/RAW_CORPUS_SOURCES.md        : 便于人工审阅的来源汇总 Markdown 表（放在 data/ 根下，不进语料目录）

只使用 Python 标准库；直连抓取（绕过本机代理），带礼貌间隔、重试和缓存（重跑不重复下载已保存网页 HTML）。
"""
import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

HDRS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 保留与农作物栽培、植保、土肥水、气象防灾相关的主题
POS_KW = [
    "小麦", "玉米", "水稻", "稻", "大豆", "油菜", "花生", "棉花", "马铃薯", "土豆", "甘薯", "红薯",
    "大蒜", "蒜", "蔬菜", "番茄", "西红柿", "黄瓜", "辣椒", "茄子", "白菜", "甘蓝", "萝卜", "芹菜",
    "韭菜", "葱", "洋葱", "生姜", "姜", "豆角", "豇豆", "菜豆", "南瓜", "冬瓜", "西瓜", "甜瓜",
    "果树", "苹果", "柑橘", "梨", "桃", "葡萄", "猕猴桃", "枣", "板栗", "茶园", "茶叶", "茶",
    "食用菌", "平菇", "香菇", "木耳", "食用菌", "杂粮", "谷子", "高粱", "荞麦", "燕麦", "绿豆",
    "芝麻", "向日葵", "甜菜", "甘蔗", "棉花", "麻", "中药材", "草莓",
    "栽培", "种植", "播种", "苗", "田间管理", "田管", "墒情", "肥水", "水肥", "施肥", "灌溉", "浇水",
    "病虫", "病害", "虫害", "防治", "防控", "条锈", "赤霉", "白粉", "锈病", "蚜虫", "飞虱", "螟",
    "草地贪夜蛾", "粘虫", "棉铃虫", "小菜蛾", "菜青虫", "红蜘蛛", "蓟马", "地老虎", "蛴螬",
    "除草", "杂草", "草害", "化控", "控旺", "倒伏", "抗旱", "干旱", "抗涝", "渍涝", "涝", "排涝",
    "冻害", "防霜", "防冻", "寒潮", "低温", "高温热害", "干热风", "寒露风", "台风", "洪涝",
    "丰收", "春耕", "春管", "三夏", "三秋", "秋播", "夏种", "秋收", "冬管", "越冬", "返青",
    "明白纸", "技术意见", "技术要点", "技术措施", "生产技术", "绿色防控", "统防统治", "防灾减灾",
    "节水", "秸秆还田", "土壤", "耕地质量", "肥力", "有机肥", "配方肥", "农药", "植保",
]
# 排除非作物栽培植保主题（畜牧、水产、农机纯机械、政策补贴等）
NEG_KW = [
    "生猪", "养猪", "仔猪", "母猪", "育肥猪", "牛羊", "肉牛", "奶牛", "肉羊", "养羊", "羔羊", "牦牛",
    "蛋鸡", "肉鸡", "养鸡", "肉鸭", "蛋鸭", "养鸭", "肉鹅", "鹅", "家禽", "禽类", "鸡舍", "猪场", "牛场",
    "羊场", "羔羊", "犊牛", "奶牛", "奶山羊", "家兔", "肉兔", "兔", "蜜蜂", "蜂", "蚕", "桑蚕",
    "水产", "鱼类", "养鱼", "池塘", "小龙虾", "虾", "蟹", "蟹池", "贝类", "海参", "牡蛎", "渔", "捕捞",
    "非洲猪瘟", "禽流感", "口蹄疫", "布病", "布鲁氏菌", "炭疽", "小反刍兽疫", "猪瘟", "猪蓝耳", "猪腹泻",
    "鸡新城疫", "鸭瘟", "兔瘟", "牛结节", "奶牛乳房炎", "瘤胃", "饲料", "饲草", "饲用豆粕",
    "农机抗灾", "拖拉机", "收割机", "烘干机", "农机具", "机械化收获", "深松", "农用柴油",
    "党建", "党支部", "党员", "书记", "讲话", "党组", "纪委", "巡察", "廉政", "主题教育",
    "座谈会", "工作会", "动员会", "启动会", "培训班开班", "领导调研", "莅临", "考察调研",
    "公示", "公告", "招标", "中标", "预算", "决算", "招聘", "人事", "职称", "补贴公示",
    "宅基地", "农村土地", "土地确权", "合作社", "家庭农场", "龙头企业", "品牌推介", "农产品展销",
    "电商", "直播带货", "消费券", "保费补贴", "保险理赔", "乡村振兴示范村", "厕所革命",
]
# 标题同时满足“含强作物信号”可豁免部分 NEG（如“猪殃殃”是麦田杂草而非养猪！）
STRONG_CROP_EXEMPT = ["猪殃殃", "牛筋草", "马唐", "狗尾草", "看麦娘", "野燕麦", "鸭跖草", "小飞蓬", "牛舌草"]


def is_target_title(title: str) -> bool:
    if not title or len(title) < 4:
        return False
    if any(k in title for k in STRONG_CROP_EXEMPT):
        return True
    if any(k in title for k in NEG_KW):
        # 若标题明确是作物栽培/植保技术文件，即使提到秸秆/饲料化利用以外的无关词也严格排除
        return False
    return any(k in title for k in POS_KW)


class TRSDivParser(HTMLParser):
    """提取 TRS_Editor（或 article 主容器）内的纯文本段落，跳过 CSS 与脚本，按 div/p/br 深度切分段落。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.capturing = False
        self.div_level = 0
        self.skip_tag = None
        self.buf = []
        self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        cls = (attrs_d.get("class") or "") + " " + (attrs_d.get("id") or "")
        if tag in ("style", "script"):
            self.skip_tag = tag
            return
        if not self.capturing and tag in ("div", "article") and "TRS_Editor" in cls:
            self.capturing = True
            self.div_level = 1
            return
        if self.capturing:
            if tag == "div":
                self.div_level += 1
                self._break()
            elif tag in ("p", "br", "li", "h1", "h2", "h3", "tr"):
                self._break()

    def _break(self):
        if self.buf:
            self.paragraphs.append("".join(self.buf))
            self.buf = []

    def handle_endtag(self, tag):
        if self.skip_tag == tag:
            self.skip_tag = None
            return
        if self.capturing:
            if tag == "div":
                self.div_level -= 1
                self._break()
                if self.div_level == 0:
                    self.capturing = False
            elif tag in ("p", "li", "h1", "h2", "h3", "tr"):
                self._break()

    def handle_data(self, data):
        if self.capturing and not self.skip_tag:
            self.buf.append(data)

    def close(self):
        super().close()
        self._break()


def clean_paragraphs(raw_ps: list[str]) -> list[str]:
    out = []
    seen = set()
    for p in raw_ps:
        t = re.sub(r"\s+", " ", p).replace("　", " ").replace("\xa0", " ").strip()
        if len(t) < 12:
            continue
        if any(t.startswith(x) for x in ("责任编辑", "来源：", "来源:", "附件下载", "相关阅读", "上一篇", "下一篇")):
            continue
        if "版权所有" in t or "备案序号" in t or "ICP备" in t or "技术支持：" in t:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def parse_article(raw_bytes: bytes, fallback_title: str) -> dict:
    head = raw_bytes[:3000].decode("ascii", errors="ignore")
    m = re.search(r'charset=["\']?([a-z0-9-]+)', head.lower())
    enc = m.group(1) if m else "utf-8"
    h = raw_bytes.decode(enc, errors="ignore")

    def meta(name):
        mm = re.search(rf'<meta[^>]+name=["\']{name}["\'][^>]+content=["\']([^"\']*)["\']', h, re.I)
        if mm:
            return mm.group(1).strip()
        mm2 = re.search(rf'<meta[^>]+content=["\']([^"\']*)["\'][^>]+name=["\']{name}["\']', h, re.I)
        return mm2.group(1).strip() if mm2 else ""

    title = meta("ArticleTitle") or fallback_title
    pubdate = meta("publishdate") or meta("PubDate") or ""
    source = meta("source") or ""

    p = TRSDivParser()
    p.feed(h)
    p.close()
    paras = clean_paragraphs(p.paragraphs)
    return {
        "title": title,
        "publishdate": pubdate,
        "source": source,
        "paragraphs": paras,
    }


def fetch_bytes(url: str, timeout: int = 8, retries: int = 2) -> bytes:
    import requests

    sess = requests.Session()
    sess.trust_env = False  # 直连，绕过本机 7890 代理
    sess.headers.update(HDRS)
    for attempt in range(retries + 1):
        try:
            r = sess.get(url, timeout=(4, timeout))
            if r.status_code == 404:
                raise FileNotFoundError(404)
            r.raise_for_status()
            return r.content
        except FileNotFoundError:
            raise
        except Exception:
            if attempt == retries:
                raise
            time.sleep(0.8 * (attempt + 1))
        finally:
            sess.close()


def collect_list_pages(base_url: str, max_pages: int) -> dict:
    items = {}
    urls = [base_url] + [urllib.parse.urljoin(base_url, f"index_{i}.htm") for i in range(1, max_pages)]

    def grab(u):
        try:
            raw = fetch_bytes(u, timeout=6, retries=1)
            return u, raw.decode("utf-8", errors="ignore")
        except Exception:
            return u, ""

    with ThreadPoolExecutor(max_workers=6) as ex:
        for u, h in ex.map(grab, urls):
            if not h:
                continue
            page_new = 0
            for m in re.finditer(r'<a\b([^>]*?)>([\s\S]*?)</a>', h, re.I):
                attrs, inner = m.group(1), m.group(2)
                hm = re.search(r'href=["\']([^"\']+)["\']', attrs)
                if not hm:
                    continue
                full = urllib.parse.urljoin(u, hm.group(1))
                if not re.search(r"/t20\d{6}_\d+\.htm$", full):
                    continue
                tm = re.search(r'title=["\']([^"\']+)["\']', attrs)
                title = tm.group(1).strip() if tm else re.sub(r"<[^>]+>", "", inner).strip()
                if not title or title.startswith(("阅读更多", "更多", "详细")) or len(title) < 4:
                    continue
                if full not in items:
                    items[full] = title
                    page_new += 1
    print(f"[列表] 栏目 {base_url} 共收集唯一文章 URL {len(items)} 篇", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/raw_docs_official")
    ap.add_argument("--meta_json", default="data/raw_docs_official_meta.json")
    ap.add_argument("--md_report", default="data/RAW_CORPUS_SOURCES.md")
    ap.add_argument("--cache_dir", default="data/raw_html_cache")
    ap.add_argument("--min_chars", type=int, default=600, help="正文少于该字数的文章不入库（避免空泛短讯）")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        ("农事指导", "http://www.agri.cn/sc/nszd/", 52),
        ("作物病虫害", "http://www.agri.cn/sc/zxjc/zwbch/", 24),
    ]
    all_urls = {}
    for cname, cbase, maxp in columns:
        its = collect_list_pages(cbase, maxp)
        for u, t in its.items():
            all_urls[u] = (t, cname)

    print(f"\n[汇总] 两个栏目共收集唯一文章 {len(all_urls)} 篇，开始标题初筛...")
    candidates = {u: v for u, v in all_urls.items() if is_target_title(v[0])}
    print(f"[筛选] 标题初筛保留 {len(candidates)} 篇（剔除畜牧水产、农机、行政会议与通知公告等）")

    def download_and_parse(u):
        cid_m = re.search(r"(t20\d{6}_\d+)\.htm$", u)
        cid = cid_m.group(1) if cid_m else hashlib.md5(u.encode()).hexdigest()[:12]
        cache_p = cache_dir / f"{cid}.html"
        if cache_p.exists() and cache_p.stat().st_size > 1000:
            raw = cache_p.read_bytes()
        else:
            raw = fetch_bytes(u)
            cache_p.write_bytes(raw)
            time.sleep(0.15)  # 礼貌限速
        title_l, cname = candidates[u]
        art = parse_article(raw, title_l)
        title = art["title"] or title_l
        # 正文二次过滤：避免标题没带负向词但正文其实是养殖/行政文
        if not is_target_title(title):
            # 正文首 300 字若含大量养殖词则也排除
            head_txt = "".join(art["paragraphs"])[:300]
            if sum(1 for k in ["猪", "牛羊", "鸡", "鸭", "饲料", "养殖"] if k in head_txt) >= 3:
                return None
        body = "\n".join(art["paragraphs"])
        if len(body) < args.min_chars:
            return None
        if sum(len(t) for t in art["paragraphs"]) < args.min_chars:
            return None
        sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        return {
            "cid": cid,
            "title": title,
            "url": u,
            "column": cname,
            "source": art["source"] or "中国农业信息网（agri.cn）",
            "publishdate": art["publishdate"][:10],
            "num_paragraphs": len(art["paragraphs"]),
            "num_chars": len(body),
            "sha256": sha,
            "body_text": body,
        }

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_and_parse, u): u for u in candidates}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                r = fut.result()
                if r is not None:
                    results.append(r)
            except Exception as e:
                print(f"[下载失败] {futs[fut]}: {e}")
            if done % 40 == 0 or done == len(candidates):
                print(f"  处理进度: {done}/{len(candidates)}，有效入库 {len(results)} 篇")

    # 内容去重（按正文 sha256）
    uniq = {}
    for r in sorted(results, key=lambda x: x["cid"]):
        if r["sha256"] not in uniq:
            uniq[r["sha256"]] = r
    results = sorted(uniq.values(), key=lambda x: x["publishdate"] or x["cid"])

    # 清理旧的 .txt 并重新写入，保证目录干净
    for old in out_dir.glob("*.txt"):
        old.unlink()

    meta_out = []
    for idx, r in enumerate(results, 1):
        fname = f"doc_{idx:04d}_{r['cid']}.txt"
        # 首行写标题行（非 # 开头，脚本会读入），其后为段落正文
        txt_content = f"{r['title']}\n{r['body_text']}\n"
        (out_dir / fname).write_text(txt_content, encoding="utf-8")
        meta_out.append({k: v for k, v in r.items() if k != "body_text"} | {"file": fname})

    Path(args.meta_json).write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 关键词领域分布统计（供论文数据集统计表参考）
    domain_groups = {
        "小麦": ["小麦"],
        "玉米": ["玉米"],
        "水稻": ["水稻", "稻飞虱", "稻瘟", "中晚稻", "早稻", "晚稻", "秧田"],
        "蔬菜（含番茄黄瓜辣椒茄子等）": ["蔬菜", "番茄", "西红柿", "黄瓜", "辣椒", "茄子", "白菜", "甘蓝", "萝卜", "瓜类"],
        "大豆/油菜/花生等油料豆科": ["大豆", "油菜", "花生"],
        "薯类/杂粮/棉花等其他作物": ["马铃薯", "甘薯", "棉花", "谷子", "高粱", "杂粮"],
        "果树/茶园/食用菌": ["果树", "苹果", "柑橘", "梨", "桃", "葡萄", "茶", "食用菌", "香菇", "平菇"],
        "大蒜/葱姜蒜类": ["大蒜", "蒜", "葱", "韭菜", "姜"],
    }
    d_counts = {k: 0 for k in domain_groups}
    for r in meta_out:
        t = r["title"]
        matched = False
        for dname, kws in domain_groups.items():
            if any(k in t for k in kws):
                d_counts[dname] += 1
                matched = True
                break
        if not matched:
            d_counts.setdefault("综合/其他（防灾、土肥、植保通用等）", 0)
            d_counts["综合/其他（防灾、土肥、植保通用等）"] += 1

    total_chars = sum(r["num_chars"] for r in meta_out)
    summary_lines = [
        "# 正式语料来源汇总（`data/raw_docs_official/`）",
        "",
        f"- 采集时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 来源网站：中国农业农村信息网（`www.agri.cn`，农业农村部信息中心主办）公开栏目“农事指导”与“作物病虫害”",
        f"- 入库文章数（过滤后、正文去重后）：**{len(meta_out)} 篇**，正文总字数约 **{total_chars:,} 字**（平均 {total_chars // max(1, len(meta_out))} 字/篇）",
        "- 每篇元数据（标题、URL、发布机构、日期、正文字数、SHA256）保存在 `raw_docs_official_meta.json`。",
        "",
        "## 主题分布（按标题关键词粗略归类）",
        "",
        "| 主题类别 | 篇数 |",
        "| --- | --- |",
    ]
    for k, v in sorted(d_counts.items(), key=lambda kv: -kv[1]):
        summary_lines.append(f"| {k} | {v} |")
    summary_lines += [
        "",
        "## 文章明细清单",
        "",
        "| 序号 | 文件名 | 标题 | 发布单位 | 发布日期 | 字数 | 原文链接 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(meta_out, 1):
        summary_lines.append(
            f"| {i} | {r['file']} | {r['title'].replace('|', ' ')} | {r['source']} | {r['publishdate']} | {r['num_chars']} | {r['url']} |"
        )
    Path(args.md_report).write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n=== 正式语料采集完成 ===")
    print(f"入库文章数: {len(meta_out)} 篇，正文总字数: {total_chars:,} 字（约 {total_chars / 10000:.1f} 万字）")
    print("主题分布:", json.dumps(d_counts, ensure_ascii=False))
    print(f"正文目录: {out_dir.resolve()}")
    print(f"来源清单: {Path(args.md_report).resolve()}")


if __name__ == "__main__":
    main()
