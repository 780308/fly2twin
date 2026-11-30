"""Create a single-file illustrated reading copy of the Truck tutorial and results."""
import argparse
import base64
import html
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt


REPORTS = Path(__file__).resolve().parents[2] / "reports/truck_refined"
CHAPTERS = {"tutorial.md": "workflow", "historical_comparison.md": "comparison"}
CSS = """
:root{color-scheme:light;font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;color:#1c3032;background:#faf9f5}
*{box-sizing:border-box}html{scroll-padding-top:2rem}body{margin:0}main{max-width:970px;margin:auto;padding:0 clamp(18px,4vw,55px) 6rem}
nav{border-bottom:1px solid #bbc8c4;display:flex;gap:1.5rem;flex-wrap:wrap;padding:1.4rem 0}
article{margin:3.5rem 0}article+article{padding-top:2rem;border-top:2px solid #257160}
h1,h2{font-family:"Noto Serif CJK SC","Songti SC",serif;line-height:1.38}h1{font-size:clamp(2rem,5vw,3rem)}
h2{margin:2.3rem 0 .6rem;font-size:1.55rem}p,li{line-height:1.95;overflow-wrap:anywhere}a{color:#006d65;text-underline-offset:.18em}
img{display:block;max-width:100%;height:auto;margin:1rem auto;border:1px solid #d7dedb;border-radius:3px}
pre{background:#eaf0ed;padding:1rem;overflow:auto;line-height:1.65}code{font-size:.93em}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.94em}td,th{padding:.6rem .7rem;border-bottom:1px solid #cdd6d2;text-align:left}th{background:#e5eeea}
@media print{nav{display:none}body{background:white}main{max-width:none;padding:0}h2{break-after:avoid}
img,tr{break-inside:avoid}pre{white-space:pre-wrap}article+article{break-before:page}}
"""


def render_chapter(source, output):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = md.parse(source.read_text())
    sections = []
    for index, block in enumerate(tokens):
        if block.type == "heading_open" and block.tag == "h2":
            anchor = f"{CHAPTERS[source.name]}-{len(sections) + 1}"
            block.attrSet("id", anchor)
            label = html.escape(tokens[index + 1].content)
            sections.append(f'<li><a href="#{anchor}">{label}</a></li>')
        for item in block.children or []:
            if item.type == "image":
                path = source.parent / unquote(item.attrGet("src"))
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                item.attrSet("src", f"data:{mimetypes.guess_type(path)[0]};base64,{encoded}")
            elif item.type == "link_open":
                target = urlsplit(item.attrGet("href"))
                if target.scheme or not target.path:
                    continue
                path = (source.parent / unquote(target.path)).resolve(strict=True)
                if path.parent == REPORTS and path.name in CHAPTERS and not target.fragment:
                    item.attrSet("href", "#" + CHAPTERS[path.name])
                else:
                    relative = quote(os.path.relpath(path, output.parent))
                    item.attrSet("href", relative + ("#" + target.fragment if target.fragment else ""))
    body = md.renderer.render(tokens, md.options, {})
    contents = '<details><summary>本章目录</summary><ul>' + "".join(sections) + '</ul></details>'
    body = body.replace("</h1>", "</h1>" + contents, 1)
    return body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")


def write(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    articles = [f'<article id="{anchor}">{render_chapter(REPORTS / name, output)}</article>'
                for name, anchor in CHAPTERS.items()]
    nav = '<nav aria-label="章节"><a href="#workflow">图解重建流程</a><a href="#comparison">历史结果与指标对比</a></nav>'
    title = html.escape("Truck 重建 · 图文教程与实测对比")
    page = (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{title}</title><style>{CSS}</style>'
            f'<main>{nav}{"".join(articles)}</main></html>')
    output.write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output.resolve())
