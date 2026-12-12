"""Build an offline Phase IX delivery, materializing every linked viewer asset."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import shutil


def copy_tree(src, dst, exclude=None):
    shutil.copytree(src, dst, symlinks=False, ignore=exclude)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def package(first, root, out, native6):
    out.mkdir()
    copy_tree(first/"delivery_001",out/"first")
    copy_tree(root/"t3_eval_001_viewer",out/"t3")
    # The first T3 gallery was served at its own HTTP root. Resolve the same
    # assets relative to the nested viewer so the compact bundle also works.
    gallery = out/"t3/index.html"
    page = gallery.read_text()
    for arm in ("T2", "T3"):
        page = page.replace(f"manifest=/{arm}/", f"manifest=../{arm}/").replace(f",/{arm}/", f",../{arm}/")
    gallery.write_text(page)
    floor = root/"floor9_003"
    copy_tree(floor/"review",out/"floor9/review")
    for rel in ("score/per_frame.csv","score/geometry.json","score/same_pixel_geometry.json"):
        (out/"floor9"/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(floor/rel,out/"floor9"/rel)
    for rel in ("score/overlays","high/frames","low/frames"):
        dest=out/"floor9"/rel
        dest.mkdir(parents=True)
        for f in (floor/rel).glob("*.jpg"):
            shutil.copy2(f,dest/f.name)
    outdoor = root/"outdoor_cpu_002"
    copy_tree(outdoor,out/"outdoor",exclude=shutil.ignore_patterns("*.npz","*.sqlite","*.db","*.npy","*.log","*.time"))
    assets = out / "assets"
    assets.mkdir()
    copy_tree(root / "native_t3_package_001/package", assets / "tum_usd")
    copy_tree(first / "eng_map_001", assets / "tum_map")
    shutil.copy2(root / "t3_spz_001/T3_full_sh3.spz", assets)
    lidar = assets / "outdoor_lidar"
    lidar.mkdir()
    for name in ("occupancy_map.npz", "traversability_map.npz", "collision_mesh.ply", "map.json"):
        shutil.copy2(first / "outdoor_map_002" / name, lidar)
    physics = assets / "physx"
    physics.mkdir()
    for name in ("physics_validation.json", "trajectory_tum_patrol.csv", "contacts_tum_patrol.csv"):
        shutil.copy2(root / "native_t3_physx_001" / name, physics)
    films = [
        ("完整 T3 · 同步合成", "tum_t3_composite_shared-measured-surface_001/tum_t0_t3_physx_composite.mp4",
         "工程通道，20.08 秒。两侧车体使用同一实走姿态和实测 TSDF 遮挡。"),
        ("T3 自身深度 · 同步合成","tum_t3_composite_own-geometry_001/tum_t0_t3_physx_composite.mp4",
         "在相同轨迹上改用高斯期望深度判断遮挡。注意近地浮点遮住车身的时刻。"),
        ("TUM 测量表面 · 原生", "native_t0_media_001/tum_t0_native_physx.mp4","Isaac Sim 5 直接记录两个实拍机位下的轮驱车。"),
        ("T3 表面赋色 · 原生","native_t3_surface_media_001/tum_t3_surface_native_physx.mp4",
         "Isaac Sim 5，来自两个训练视角的 T3 颜色投到实测 TSDF 上。19,267 个表面顶点获赋色。"),
    ]
    if native6:
        films.insert(0,("完整 SH3 · 原生", native6, "Isaac Sim 6 的完整粒子场、可见性开关与动态刚体逐帧验收。"))
    sources=[]
    for number,(title, rel, caption) in enumerate(films):
        path=root/rel
        dest=Path("motion")/f"{number+1:02d}_{path.name}"
        (out/dest).parent.mkdir(exist_ok=True)
        shutil.copy2(path,out/dest)
        sources.append(dict(title=title,path=dest.as_posix(),caption=caption))
    sources.insert(0,dict(title="King’s Hall · 原生长巡航",path="first/kings_hall_long_range_robot_patrol.mp4",
                          caption="12.499 m 实走，101.77 秒，3,053 帧。点击第一轮展示可切换俯视与技术叠加。"))
    rows = ''.join(f'<button type="button" data-i="{i}" aria-pressed="{str(i==0).lower()}">{escape(x["title"])}</button>' for i,x in enumerate(sources))
    template=Path(__file__).with_name("completion.html").read_text()
    (out/"index.html").write_text(template.replace("{{BUTTONS}}",rows).replace("{{FILMS}}",json.dumps(sources,ensure_ascii=False)))
    (out/"使用说明.txt").write_text("先打开 index.html 观看影片。完整的交互式高斯和点云需要本地 HTTP。\n"
        "在本目录执行 python3 -m http.server 8129 --bind 127.0.0.1 后打开 http://127.0.0.1:8129/ 。\n"
        "点击固定机位对照→三维重开，可以切换完整 SH3、训练种子及可见深度点云。图表、短片与传感器逐帧证据在断网时也可用。\n")
    files=[p for p in sorted(out.rglob("*")) if p.is_file()]
    with (out/"artifacts.sha256").open("w") as stream:
        for p in files: stream.write(f"{digest(p)}  {p.relative_to(out)}\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("first","root","out"): p.add_argument(k,type=Path)
    p.add_argument("--native6",help="verified full-Gaussian native movie relative to completion runs")
    package(**vars(p.parse_args()))
