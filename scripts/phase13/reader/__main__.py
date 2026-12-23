"""Build an offline reading copy from one local, committed Fly2Twin revision."""
import argparse
from hashlib import sha256
from html import escape, unescape
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import unicodedata
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import markdown

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STUDY = Path("study/phase13")
GRAPH = Path("docs/pipeline/phase13_pipeline.md")
INCLUDE = ("LICENSE", "THIRD_PARTY_NOTICES.md", "licenses", "study/phase13", "study/phase12",
           "study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json",
           "study/phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3",
           "docs/pipeline/phase12_pipeline.md", str(GRAPH), "scripts/phase6/dynamics/safety.py",
           "scripts/phase7/patrol/patrol.py", "scripts/phase9/navigation/route.py",
           "scripts/phase9/navigation/run.sh", "scripts/phase10/display/layout.py", "scripts/phase12",
           "scripts/phase13")
VIEW = "study/phase13/replay/guide.html"
CHAPTERS = ("从 RGB-D 到场景", "坐标、尺度和时间", "VR-Robo 高斯相机",
            "Habitat-GS 通行", "自己核对分母", "复现低障分歧")
TOPICS = {"README":"验收与结论", "engineering":"多场景构建", "visual/README":"画质与粗定位",
          "physical/README":"通行与独立参考", "external":"两个外部项目", "cost":"时间与资源",
          "research":"研究判断", "reproduce":"复跑命令", "artifacts":"服务器取回",
          "review":"独立复核", "STATUS":"过程记录", "NOTICE":"署名与许可"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export_source(tree, commit):
    archive = subprocess.check_output(["git", "archive", "--format=tar", commit, *INCLUDE], cwd=REPO)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as t:
        for member in t:
            if member.isdir() or member.name == "scripts/phase12/index.html":
                continue
            key = Path(member.name)
            if not member.isfile() or key.is_absolute() or ".." in key.parts:
                raise ValueError(member.name)
            target = tree / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f, t.extractfile(member) as src:
                shutil.copyfileobj(src, f)


def slug(text, _sep):
    safe = "".join(c for c in text.lower().strip() if c in "-_ " or unicodedata.category(c)[0] not in "PS")
    return safe.replace(" ", "-")


def snapshot(tree):
    pages = [GRAPH] + sorted(p.relative_to(tree) for p in (tree / STUDY).rglob("*.md"))
    diagrams, bodies = {}, {}
    for p in pages:
        def diagram(m):
            key = "flow_" + str(len(diagrams)+1)
            diagrams[key] = m[1]
            return "\n\nFIGURE_" + key + "_END\n\n"
        bodies[p] = re.sub(r"```mermaid\s*\n([\s\S]*?)```", diagram, (tree / p).read_text())
    if len(diagrams) != 11:
        raise ValueError("Expected the five pipeline and six learning diagrams")
    subprocess.run([os.environ["NODE"], HERE/"charts.cjs", tree/"book"], input=json.dumps(diagrams),
                   text=True, check=True)
    return diagrams, bodies


def rel(path, start):
    return os.path.relpath(path, start.parent)


def shell(location, title, body, commit):
    def ref(doc):
        return rel(doc, location)
    nav = " ".join(f'<a href="{ref(page)}">{text}</a>' for page, text in (
        ("study/phase13/README.html","验收"), (VIEW,"交互查看"),
        ("study/phase13/learn/README.html","六章自学"),("docs/pipeline/phase13_pipeline.html","流程图"),
        ("study/phase13/reproduce.html","复跑")))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>{escape(title)} · Fly2Twin</title>
<link rel="stylesheet" href="{ref('book/reader.css')}"></head>
<body id="top"><div class="bar"><header>
<a class="brand" href="{ref('index.html')}">Fly2Twin <span>PHASE XIII</span></a>
<nav aria-label="研究导航">{nav}</nav></header></div>
{body}
<footer><span>研究快照　{commit[:12]}　·　<a href="{ref('study/phase13/NOTICE.html')}">原始来源与权利说明</a></span>
<a href="#top">回到页首 ↑</a></footer></body></html>
"""


def page(tree, doc, text, diagrams, docs, commit, chapters):
    reader = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                               extension_configs={"toc":{"slugify":slug}})
    body = reader.convert(text)
    title = re.search(r"^# (.+)", text, flags=re.M)
    title = title[1] if title else doc.stem
    def link(m):
        attr, url = m[1], m[2]
        parts = urlsplit(unescape(url))
        if parts.netloc or parts.scheme:
            return m[0]
        target = (tree/doc.parent / unquote(parts.path)).resolve() if parts.path else tree/doc
        key = target.relative_to(tree)
        if not target.exists():
            raise ValueError(f"Missing link {doc} -> {url}")
        if key in docs:
            path = rel(key.with_suffix(".html"), doc)
        elif key == STUDY/"replay/index.html":
            path = rel(VIEW, doc)
        else:
            return m[0]
        return f'{attr}="{path}' + ("#"+escape(parts.fragment) if parts.fragment else "") + '"'
    body = re.sub(r'(src|href)="([^"]+)"', link, body)
    def figure(m):
        key = m[1]
        url = rel(Path("book")/(key+".svg"),doc)
        svg = (tree/"book"/(key+".svg")).read_text()
        width = round(float(re.search(r'viewBox="0 0 ([0-9.]+) ', svg)[1]))
        return (f'<figure style="--original:{width}px">'
                f'<input id="zoom_{key}" type="checkbox"><label for="zoom_{key}">按原始尺寸展开，可滑动</label>'
                f'<div class="stage" tabindex="0"><img src="{url}" alt="流程图 {key[5:]}"></div>'
                f'<figcaption><a href="{url}">单独打开矢量图</a></figcaption>'
                f'<details><summary>查看 Mermaid 源码</summary>'
                f'<pre><code>{escape(diagrams[key])}</code></pre></details></figure>')
    body = re.sub(r"<p>FIGURE_(flow_\d+)_END</p>", figure, body)
    if "FIGURE_flow_" in body:
        raise ValueError(f"Unrendered diagram in {doc}")
    body = body.replace("<table>",'<div class="scroll" tabindex="0"><table>').replace("</table>","</table></div>")
    def anchor(key, label):
        target = key.with_suffix(".html")
        active = ' aria-current="page"' if key == doc else ""
        return f'<a href="{rel(target,doc)}"{active}>{escape(label)}</a>'
    side = '<h2>个人学习</h2>' + anchor(STUDY/"learn/README.md","速览与动手路线")
    for i, (key, label) in enumerate(zip(chapters, CHAPTERS), 1):
        side += anchor(key, f"{i:02}　{label}")
    side += '<h2>研究记录</h2>'
    for name, label in TOPICS.items():
        side += anchor(STUDY/(name+".md"), label)
    tail = f'<a href="{doc.name}">原始 Markdown</a>'
    if doc in chapters and chapters.index(doc) < len(CHAPTERS)-1:
        i = chapters.index(doc)+1
        tail += anchor(chapters[i], f"下一章　{CHAPTERS[i]} →")
    frame = f'<main><aside>{side}</aside><article>{body}<hr><div class="links">{tail}</div></article></main>'
    (tree/doc.with_suffix(".html")).write_text(shell(doc, title, frame, commit))


def front(tree, commit):
    cards = [
        ("01　看同一帧", "三路机载画面共用 602 个仿真时刻。定位第 412 步，比较桌沿与地面的缺面。", VIEW+"#drive"),
        ("02　核对实拍", "100 个同位姿对照中，哪些只是画面更像，哪些也让粗定位命中？", VIEW+"#vision"),
        ("03　试一条路", "192 个端点对。先选 ICL 的 s2-08，看直走受阻时两条绕路怎样走。", VIEW+"#paths"),
        ("04　追一个像素", "用 12,455 的深度读数，从手持相机算到机器人相机。", "study/phase13/learn/02_coordinates.html"),
        ("05　检查低机位", "对照三场低处观测，看看没有真实车载参考时，哪些判断需要保留。", VIEW+"#low"),
        ("06　带走场景", "选照片网格、烘焙网格或完整高斯，按摘要取回和验证。","study/phase13/artifacts.html")]
    tiles = "".join(f'<a href="{url}"><strong>{title}</strong><span>{caption}</span></a>' for title,caption,url in cards)
    body = f"""<main class="cover"><section class="hero"><div>
<p class="eyebrow">室内 RGB-D　/　2026.12.23</p>
<h1>一间房，三种画面，<br>小车能走多远？</h1>
<p>照片网格先交付，高斯按需接入。用同一条轮驱轨迹比较三种画面，再到另一间办公室和一间合成客厅检查这个选择。</p>
<div class="links"><a class="button" href="{VIEW}">打开交互查看器 →</a><a href="study/phase13/README.html">读验收报告</a></div>
</div><div><video controls preload="metadata" playsinline poster="study/phase13/media/frame_0412.jpg"
src="study/phase13/media/fr1_onboard.mp4" aria-label="同刻三路仿真机载视角"></video>
<small>Freiburg1 Room　·　仿真轮驱 1.517 m　·　封面为 3.433 秒</small></div></section>
<section class="grid" aria-label="六个入口">{tiles}</section>
<p class="mini">建议先读<a href="study/phase13/learn/README.html">六章自学</a>的 15 分钟路线。
<a href="study/phase13/research.html">研究判断</a>和<a href="study/phase13/cost.html">实测成本</a>可直接查阅。
本包支持断网阅读、播放和五项随库练习。原始数据、训练、完整模型及外部组件运行需使用服务器。</p></main>"""
    (tree/"index.html").write_text(shell(Path("index.html"), "室内仿真资产实测", body, commit))


def make(out, revision):
    out.mkdir(parents=True)
    commit = subprocess.check_output(["git","rev-parse","--verify",revision+"^{commit}"],cwd=REPO,text=True).strip()
    tree = out/"Fly2Twin-Phase13"
    tree.mkdir()
    export_source(tree, commit)
    (tree/"book").mkdir()
    shutil.copyfile(HERE/"reader.css",tree/"book/reader.css")
    diagrams, bodies = snapshot(tree)
    chapters = sorted(p for p in bodies if p.parent == STUDY/"learn" and p.name[:2].isdigit())
    if len(chapters) != 6:
        raise ValueError("Unexpected lesson count")
    for p, text in bodies.items():
        page(tree, p, text, diagrams, bodies, commit, chapters)
    viewer = (tree/STUDY/"replay/index.html").read_text()
    viewer = viewer.replace('href="../README.md"', 'href="../README.html"')
    viewer = viewer.replace("<header>",'<header><a href="../../../index.html">← 阅读首页</a>',1)
    (tree/VIEW).write_text(viewer)
    front(tree, commit)
    (tree/"REVISION.txt").write_text(commit+"\n")
    (tree/"SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(tree)}\n"
                                          for f in sorted(tree.rglob("*")) if f.is_file()))
    package = out/(tree.name+".zip")
    with ZipFile(package,"x") as z:
        for p in sorted(tree.rglob("*")):
            if p.is_file():
                info = ZipInfo(str(p.relative_to(out)))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                z.writestr(info, p.read_bytes())
    with ZipFile(package,"r") as z:
        if z.testzip() is not None:
            raise ValueError("CRC failed")
        report = dict(revision=commit, pages=len(bodies), diagrams=len(diagrams), entries=len(z.filelist),
                      markdown=markdown.__version__, package=package.name, bytes=package.stat().st_size,
                      sha256=digest(package), contents_sha256=digest(tree/"SHA256SUMS"))
    (out/"SHA256SUMS").write_text(f"{report['sha256']}  {package.name}\n")
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,required=True)
    parser.add_argument("--revision", default="HEAD")
    args=parser.parse_args()
    make(args.out.resolve(), args.revision)
