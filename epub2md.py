#!/usr/bin/env python3
"""
将 EPUB 电子书按书签(TOC)章节拆分为多个 Markdown 文件。

- 每个 TOC 书签条目 -> 一个 .md 文件（文件名按书签顺序编号）
- 文档中的图片全部导出到 ./images/，Markdown 以相对路径 ./images/xxx 嵌入
- 标题层级 h1-h6 原样映射为 Markdown # ~ ######（h7/h8 降级为 ###### 加粗）
- 行内格式: i/em -> *斜体*, b/strong -> **粗体**, sub/sup 保留 HTML 标签
- 图 <figure> -> 独立图片行 + 斜体图注; 行内 <img>（公式等）-> 行内图片
- 章末注释 -> "## Notes" 区块（引用样式）

用法: python3 epub2md.py [book.epub] [输出目录]
"""

import re
import string
import sys
import warnings
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import CData, Comment, Declaration, Doctype, ProcessingInstruction

try:
    from bs4 import XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:
    pass

EPUB_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "Understanding_DeepLearning.epub")
OUT_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
IMG_REL = "./images"          # markdown 中引用图片的相对路径
IMG_DIR = OUT_DIR / "images"  # 图片实际输出目录

HEADINGS = {f"h{i}": i for i in range(1, 9)}
VOID_OK = True  # placeholder

# ---------------------------------------------------------------- utilities

PUNCT_EDGE = set(string.punctuation) - {"\\"}


def _edge_punct(text: str) -> bool:
    """强调内容以标点开头/结尾时, `*` 分隔符会因 flanking 规则解析失败."""
    if not text:
        return False
    first, last = text[0], text[-1]
    first_bad = first == "\\" or first in PUNCT_EDGE
    last_bad = last in PUNCT_EDGE and not text.endswith("\\" + last)
    return first_bad or last_bad



UNICODE_SPACES = dict.fromkeys(map(ord, "\u00a0\u2002\u2003\u2008\u2009\u202f\u2007"), " ")


def norm_ws(text: str) -> str:
    """规范化空白: 各种 unicode 空格 -> 普通空格, 连续空白折叠."""
    return re.sub(r"[ \t]+", " ", text.translate(UNICODE_SPACES))


def esc_text(text: str) -> str:
    """转义正文中会干扰 Markdown 的字符."""
    text = text.replace("\\", "\\\\")
    text = re.sub(r"([*_`\[\]])", r"\\\1", text)
    text = text.replace("<", "&lt;")
    return text


def escape_leading(line: str) -> str:
    """行首字符若会被 Markdown 误解析为结构, 则转义."""
    return re.sub(r"^([#>\-+=]|(\d+)[.)])", lambda m: "\\" + m.group(0), line)


def collapse(text: str) -> str:
    return norm_ws(text).strip()


# ---------------------------------------------------------------- converter

class Converter:
    def __init__(self, zip_ref: zipfile.ZipFile):
        self.zip = zip_ref
        self.used_images: set[str] = set()

    # ---- images ----------------------------------------------------------

    def img_markdown(self, tag: Tag) -> str:
        src = tag.get("src", "")
        name = Path(unquote(urlparse(src).path)).name
        if not name:
            return ""
        self.used_images.add(name)
        alt = collapse(tag.get("alt") or name)
        alt = re.sub(r"[\[\]]", "(", alt)
        return f"![{alt}]({IMG_REL}/{name})"

    # ---- inline ----------------------------------------------------------

    def render_inline(self, node) -> str:
        """渲染行内内容（可以出现在段落中的元素）."""
        if isinstance(node, (Comment, CData, Declaration, Doctype, ProcessingInstruction)):
            return ""
        if isinstance(node, NavigableString):
            if str(node).strip() == "" and "\n" in str(node):
                return " "
            return esc_text(str(node))
        if not isinstance(node, Tag):
            return ""
        name = node.name
        if name in ("i", "em"):
            return self._wrap(node, "*")
        if name in ("b", "strong"):
            return self._wrap(node, "**")
        if name == "sub":
            inner = collapse(self.render_children(node))
            return f"<sub>{inner}</sub>" if inner else ""
        if name == "sup":
            inner = collapse(self.render_children(node))
            return f"<sup>{inner}</sup>" if inner else ""
        if name == "img":
            return self.img_markdown(node)
        if name == "a":
            href = node.get("href", "")
            if href.startswith(("http://", "https://")):
                text = collapse(self.render_children(node)) or href
                return f"[{text}]({href})"
            return self.render_children(node)  # 内部锚点: 仅保留文字
        if name == "br":
            return "\n"
        if name == "code":
            inner = self.render_children(node)
            return f"`{inner}`" if inner.strip() else ""
        # 透明容器: span / cite / mark ...
        return self.render_children(node)

    def render_children(self, tag: Tag) -> str:
        return "".join(self.render_inline(c) for c in tag.children)

    def _wrap(self, node: Tag, mark: str) -> str:
        inner = self.render_children(node)
        m = re.match(r"^(\s*)(.*?)(\s*)$", inner, re.S)
        lead, core, trail = m.groups()
        if not core.strip():
            return inner
        # 纯标点的斜体/粗体(出版商用来排字距的写法, 如 441<i>,</i>000)直接还原为明文
        if not re.search(r"[\w\u4e00-\u9fff]", core):
            return core
        # 内容含 sub/sup/行内图片, 或边界为标点时, `*` 会因 Markdown flanking
        # 规则解析失败(如 Σ*<sub>i</sub>* 或 */I*), 改用 <em>/<strong> 保证渲染无歧义
        if node.find(["sub", "sup", "img"]) is not None or _edge_punct(core):
            html_tag = "strong" if mark == "**" else "em"
            return f"{lead}<{html_tag}>{core}</{html_tag}>{trail}"
        return f"{lead}{mark}{core}{mark}{trail}"

    # ---- blocks ----------------------------------------------------------

    def render_blocks(self, elem) -> list[str]:
        out: list[str] = []
        for child in elem.children:
            if isinstance(child, (Comment, CData, Declaration, Doctype, ProcessingInstruction)):
                continue
            if isinstance(child, NavigableString):
                text = collapse(str(child))
                if text:
                    out.append(escape_leading(esc_text(text)))
                continue
            if isinstance(child, Tag):
                out.extend(self.render_block(child))
        return out

    def render_block(self, tag: Tag) -> list[str]:
        name = tag.name
        cls = " ".join(tag.get("class") or [])

        if name in HEADINGS:
            text = collapse(self.render_children(tag).replace("\n", " "))
            level = HEADINGS[name]
            if not text:
                return []
            if level <= 6:
                return [f"{'#' * level} {text}"]
            return [f"###### **{text}**"]  # h7/h8 降级

        if name == "p":
            return self._paragraph(tag)

        if name == "figure":
            parts = []
            img = tag.find("img")
            if img is not None:
                parts.append(self.img_markdown(img))
            cap = tag.find("figcaption")
            if cap is not None:
                parts.extend(self.render_block(cap))
            return parts or self.render_blocks(tag)

        if name == "figcaption":
            # 图注整体用斜体; 内部已含 * 强调记号时改用 <em>,
            # 避免 `_..._` 与内部 `*`/`**` 嵌套解析错乱
            cap_text = collapse(self.render_children(tag))
            if not cap_text:
                return []
            if "*" in cap_text:
                return [f"<em>{cap_text}</em>"]
            return [f"_{cap_text}_"]

        if name == "img":
            md = self.img_markdown(tag)
            return [md] if md else []

        if name in ("ul", "ol"):
            lines = self._list(tag, ordered=(name == "ol"), indent="")
            return ["\n".join(lines)] if lines else []

        if name == "blockquote":
            inner = self.render_blocks(tag)
            quoted = [f"> {line}" for block in inner for line in block.split("\n")]
            return ["\n".join(quoted)] if quoted else []

        if name == "aside":
            text = collapse(self.render_children(tag))
            if not text:
                return []
            text = re.sub(r"^(\d+)\s+", r"**\1.** ", text)  # 脚注编号加粗
            return [f"> {text}"]

        if name == "hr":
            return ["---"]

        if name == "pre":
            code = tag.get_text()
            return ["```\n" + code.rstrip() + "\n```"]

        if name == "table":
            return self._table(tag)

        if name == "section":
            out = []
            if "BS_noteSec" in cls:  # 章末注释区, 添加标题保持层级
                out.append("## Notes")
            out.extend(self.render_blocks(tag))
            return out

        if name in ("header", "footer", "div", "main", "nav", "article", "span", "figcaption-wrap"):
            return self.render_blocks(tag)

        # 未知标签: 若含有块级子元素则递归, 否则按行内文本渲染
        if tag.find(["p", "div", "section", "figure", "ul", "ol", "table"] + list(HEADINGS)):
            return self.render_blocks(tag)
        text = collapse(self.render_children(tag))
        return [escape_leading(esc_text(text))] if text else []

    def _paragraph(self, tag: Tag) -> list[str]:
        raw = self.render_children(tag)
        if not raw.strip():
            return []
        # <br/> 产生换行 -> 硬换行; 其余空白折叠
        lines = [collapse(seg) for seg in raw.split("\n")]
        lines = [ln for ln in lines if ln]
        if not lines:
            return []
        body = "  \n".join(escape_leading(ln) for ln in lines)
        return [body]

    def _list(self, tag: Tag, ordered: bool, indent: str) -> list[str]:
        lines: list[str] = []
        idx = 1
        for li in tag.find_all("li", recursive=False):
            marker = f"{idx}. " if ordered else "- "
            chunks: list[str] = []
            nested: list[list[str]] = []
            for sub in li.children:
                if isinstance(sub, Tag) and sub.name in ("ul", "ol"):
                    nested.append(self._list(sub, sub.name == "ol", indent + "    "))
                elif isinstance(sub, Tag) and sub.name == "p":
                    chunks.append(self.render_children(sub))
                else:
                    chunks.append(self.render_inline(sub))
            text = collapse(" ".join(chunks))
            lines.append(f"{indent}{marker}{text}".rstrip())
            for nb in nested:
                lines.extend(nb)
            idx += 1
        return lines

    def _table(self, tag: Tag) -> list[str]:
        rows: list[list[str]] = []
        header_done = False
        for tr in tag.find_all("tr"):
            cells = [collapse(self.render_children(c)) for c in tr.find_all(["td", "th"])]
            if not cells:
                continue
            rows.append(cells)
            if not header_done and tr.find("th") is not None:
                rows.append([":---"] * len(cells))
                header_done = True
        if not rows:
            return []
        width = max(len(r) for r in rows)
        md = "\n".join("| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows)
        return [md]


# ---------------------------------------------------------------- toc / io

def load_toc(zip_ref: zipfile.ZipFile) -> list[tuple[str, str]]:
    """解析 toc.ncx 书签, 返回 [(label, xhtml路径), ...] 按播放顺序."""
    ncx = BeautifulSoup(zip_ref.read("OPS/toc.ncx"), "xml" if False else "html.parser")
    entries = []
    for nav in ncx.find_all("navpoint"):
        label = collapse(nav.navlabel.get_text())
        src = nav.content.get("src", "").split("#")[0]
        entries.append((label, src))
    return entries


def slugify(label: str) -> str:
    label = re.sub(r"^\d+:\s*", "", label)  # "1: Introduction" -> "Introduction"
    s = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()
    return s or "chapter"


def main():
    if not EPUB_PATH.exists():
        sys.exit(f"找不到 EPUB 文件: {EPUB_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(EPUB_PATH) as zf:
        toc = load_toc(zf)
        print(f"书签条目: {len(toc)}")

        conv = Converter(zf)
        zip_names = set(zf.namelist())
        written = []

        for order, (label, src) in enumerate(toc):
            path = "OPS/" + src.lstrip("/")
            if path not in zip_names:
                print(f"  [警告] 找不到 {path}, 跳过: {label}")
                continue
            soup = BeautifulSoup(zf.read(path), "html.parser")
            body = soup.body or soup
            blocks = conv.render_blocks(body)

            # 清理: 去掉全空块; 书中已有散文式 Notes 章节时, 末尾脚注区改用 Endnotes 避免重名
            blocks = [b for b in blocks if b.strip()]
            if blocks.count("## Notes") > 1:
                for i in range(len(blocks) - 1, -1, -1):
                    if blocks[i] == "## Notes":
                        blocks[i] = "## Endnotes"
                        break
            md = "\n\n".join(blocks).strip() + "\n"

            filename = f"{order:02d}_{slugify(label)}.md"
            (OUT_DIR / filename).write_text(md, encoding="utf-8")
            written.append((filename, label, len(blocks)))
            print(f"  {filename:40s} <- {label}")

        # 导出被引用的图片
        missing, copied = [], 0
        for img in sorted(conv.used_images):
            zpath = f"OPS/images/{img}"
            if zpath not in zip_names:
                missing.append(img)
                continue
            target = IMG_DIR / img
            if not target.exists() or target.stat().st_size == 0:
                target.write_bytes(zf.read(zpath))
            copied += 1

    print("\n===== 摘要 =====")
    print(f"Markdown 文件: {len(written)} 个 -> {OUT_DIR}/")
    print(f"导出图片:     {copied} 张 -> {IMG_DIR}/")
    if missing:
        print(f"[警告] EPUB 中缺失 {len(missing)} 张被引用的图片: {missing[:10]} ...")


if __name__ == "__main__":
    main()
