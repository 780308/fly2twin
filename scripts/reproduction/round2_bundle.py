"""Package the native simulation assets, SH3 viewer and verified replay for transfer."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from recon.io.common import digest


def package(root, export):
    repo = Path(__file__).resolve().parents[2]
    inputs = {}

    def add(path, name):
        if not path.is_file() or name in inputs:
            raise ValueError(f"Invalid bundle entry {name}: {path}")
        inputs[name] = path

    for name in (
        "controls.js",
        "replay.js",
        "report.md",
        "video/walkthrough.mp4",
        "video/walkthrough_cameras.npz",
    ):
        add(root / name, name)
    for name in (
        "video/walkthrough_video_check.json",
        "video/walkthrough_quality.json",
        "omega/access.json",
        "omega/smoke_inputs.jpg",
        "audit/omega_checks.json",
        "omega/preflight.json",
        "omega/walkthrough_interface.json",
        "audit/sim_checks.json",
        "audit/video_checks.json",
        "audit/package-native-check.json",
    ):
        add(root / name, name)
    for folder in ("replay", "sim"):
        for file in sorted((root / folder).rglob("*")):
            relative = file.relative_to(root)
            if (
                file.is_file()
                and not set(relative.parts) & {"vendor", "__pycache__"}
                and file.suffix.lower()
                in {".json", ".npz", ".png", ".md", ".csv", ".npy", ".txt", ".jpg"}
            ):
                add(file, relative.as_posix())
    for file in export.iterdir():
        if file.is_file():
            add(file, "visual/" + file.name)
    for folder in ("src", "vendor"):
        for file in sorted((repo / "viewer" / folder).rglob("*")):
            if file.is_file() and file.suffix.lower() not in {".map", ".ts"}:
                add(file, "viewer/" + file.relative_to(repo / "viewer").as_posix())
    add(repo / "viewer/index.html", "viewer/index.html")
    add(repo / "LICENSE", "LICENSE")
    add(repo / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")
    add(repo / "scripts/reproduction/round2_serve.py", "open_scene.py")
    for folder in ("sim", "io"):
        for file in sorted((repo / "recon" / folder).glob("*.py")):
            if folder == "sim" or file.name in ("__init__.py", "common.py", "ply.py"):
                add(file, "native/recon/" + folder + "/" + file.name)
    add(repo / "recon/__init__.py", "native/recon/__init__.py")
    html = (
        (root / "index.html")
        .read_text()
        .replace(
            '<script src="replay.js">',
            '<script>window.round2Portable=true;</script><script src="replay.js">',
        )
    )
    readme = """# S20 outdoor1 · 三维重建与仿真资产

解压整个目录，在解压根目录运行 python open_scene.py，浏览器打开 http://127.0.0.1:8766/。也可直接打开 index.html 浏览视频和轨迹；原生三维查看器使用本机 HTTP。

visual/ 下的 scene.json、SH3 高斯、融合点云和相机共用源场景坐标。sim/scene.npz 的 world_from_export 和 export_from_world 连接源场景与仿真坐标。用 numpy.load(path, allow_pickle=False) 读取 scene.npz、pairs.npz 和 eval/episodes.npz。使用 native/ 中的 Fly2Twin 仿真模块可重新评测，策略依赖、模型版本、假设尺度及运行依据见 sim/ 内的运行记录。第三方策略源码和它的权重按各自上游说明取得。

通过 SHA256SUMS 检查传输完整性。video/walkthrough.mp4 为 PGSR 前馈基线的完整高斯渲染，walkthrough_cameras.npz 为逐帧相机。
"""
    runnable = """from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'native'))
from recon.sim import cli
parser = argparse.ArgumentParser(description='Fly2Twin native simulation')
cli.register(parser.add_subparsers(dest='command', required=True))
cli.dispatch(parser.parse_args())
"""
    readme += """
## 重跑原生策略
用本机已安装的 Fly2Twin sim Python 环境，在本目录运行（不带 --limit 会运行全部起终点）。将两个参数替换为本机安装的上游依赖与权重路径。

    python run_native.py sim eval sim/scene.npz sim/pairs.npz rerun --diffdrone /path/to/Diffable_Drone_Pytorch3D --checkpoint /path/to/exp21_grad_clip_goal_best_ar.pth --checkpoint-sha256 66096218d3f508de615a8478c511fe564746f0a39bf7075a406d53257d841174 --save-depth

实跑使用 Python 3.11、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.7.0 和 Numba 0.68.1。源码提交与权重下载地址见 sim/RUN.md。策略权重 SHA-256 记录在 sim/eval/summary.json 的 checkpoint_sha256 字段。
"""
    generated = {
        "index.html": html.encode(),
        "OPEN.md": readme.encode(),
        "run_native.py": runnable.encode(),
    }
    checks = [f"{digest(path)}  {name}" for name, path in inputs.items()]
    checks += [
        f"{hashlib.sha256(content).hexdigest()}  {name}"
        for name, content in generated.items()
    ]
    generated["SHA256SUMS"] = ("\n".join(sorted(checks)) + "\n").encode()
    out = root / "s20_asset.zip"
    tmp = out.with_suffix(".partial")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as zip_file:
        for name, path in inputs.items():
            zip_file.write(path, name)
        for name, content in generated.items():
            zip_file.writestr(name, content)
    with zipfile.ZipFile(tmp) as archive:
        failure = archive.testzip()
        if failure:
            raise ValueError(f"CRC failure for {failure}")
    tmp.replace(out)
    (root / "bundle.json").write_text(
        json.dumps(
            dict(
                path=out.name,
                bytes=out.stat().st_size,
                sha256=digest(out),
                entries=len(inputs) + len(generated),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    package(args.root.resolve(), args.export.resolve())
