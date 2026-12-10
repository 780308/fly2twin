"""Build the portable Chinese viewing page from evidence next to the final film."""
import argparse
import html
import json
from pathlib import Path


def build(folder):
    physics = json.loads((folder / "physics_validation.json").read_text())
    capture = json.loads((folder / "capture_receipt.json").read_text())
    ledger = [json.loads(line) for line in (folder / "native_frames.jsonl").read_text().splitlines()]
    stats = physics["native_metrics"]
    title = {"room": "房间全景", "departure": "机器人出发", "follow": "跟拍巡航", "turn": "转向", "park": "停车"}
    chapters = []
    for row in ledger:
        shot = row["render"]["shot"]
        if not chapters or chapters[-1][1] != shot:
            chapters.append((row["t_s"], shot))
    buttons = "".join(f'<button data-time="{t:.4f}"><b>{int(t)//60:02}:{int(t)%60:02}</b> {html.escape(title.get(shot,shot))}</button>' for t,shot in chapters)
    figures = [
        ("original.webp", "TUM 原始照片", "第 173 帧可见木地板、方框、试验设备和白色支架。"),
        ("source_view.webp", "从原采集机位看重建", "相机沿原光轴取景，16:9 裁幅。金色顶板机器人由本次仿真加入。"),
        ("room.webp", "巡航区域", "建立镜头给出机器人、地面标记和周围结构的位置关系。"),
        ("robot.webp", "机器人近景", "ROBOTIS Burger 模型的驱动轮、分层底盘与激光雷达。"),
        ("floor.webp", "局部地面", "本次巡航使用的已测地板和附近结构。"),
        ("overlay.webp", "物理碰撞层", "相同机位叠加冻结碰撞网格，便于对照可见表面。"),
    ]
    if (folder / "underbody.webp").is_file():
        figures.extend([("underbody.webp", "底盘装配", "原生静态仰视，可核对两驱动轮与后部支撑的相对位置。"),
                        ("support.webp", "后支撑特写", "半径 6 mm 的被动滚珠。在装配检查视图中隐藏房间以观察底盘。")])
    cards = "".join(f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="{name}"></a><figcaption><strong>{name}</strong>{desc}</figcaption></figure>' for src,name,desc in figures)
    metrics = [(f'{stats["path_length_m"]:.2f} m','实测行程'),
               (f'{stats["end_error_m"]*1000:.1f} mm','闭环终点误差'),
               (f'{stats["min_map_swept_clearance_m"]*100:.1f} cm','最小地图净距'),
               (f'{stats["collision_events_n"]}','非支撑碰撞事件')]
    values = "".join(f'<div><strong>{v}</strong><span>{k}</span></div>' for v,k in metrics)
    links = [("experiment_report.md","实验报告"),("scene_alignment_report.md","场景配准"),
             ("robot_asset_report.md","机器人装配"),("independent_review.md","独立验收"),
             ("reproduce.md","复现实验"),("scene_package.zip","完整 USD 工程"),
             ("source.zip","运行与验收源码"),("recorded_source.zip","录制时的源码"),("trajectory.csv","120 Hz 轨迹与控制"),
             ("physics_validation.json","物理记录"),("video_receipt.json","成片记录"),
             ("native_frames.jsonl","逐帧索引"),("evidence.zip","运行与复核原始记录"),
             ("artifacts.sha256","文件校验值")]
    downloads = "".join(f'<a href="{path}">{label}</a>' for path,label in links)
    film = "robot_patrol_real_scene_final.mp4"
    tech = "robot_patrol_technical_demo.mp4"
    featured = f'<video id="main" controls playsinline preload="metadata" poster="poster.webp"><source src="{film}" type="video/mp4"></video>'
    technical = (f'<section><h2>技术演示</h2><p>右侧按画面对应的物理步显示规划路线、累计实测轨迹、朝向、轮速与地面反力。坐标图每格对应冻结地图的栅格。</p><video controls preload="none" playsinline poster="technical.webp" src="{tech}"></video></section>' if (folder/tech).is_file() else '')
    markup = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Freiburg1 Room · 机器人巡航 | Fly2Twin</title>
<style>
*{{box-sizing:border-box}}html{{background:#f2eee5;color:#182523;font:16px/1.65 system-ui,sans-serif}}
body{{margin:0}}main{{width:min(1100px,94%);margin:0 auto}}header{{margin:48px 0 22px}}h1,h2,p,figure{{margin:0}}h1{{font-size:clamp(30px,4.7vw,58px);line-height:1.16;letter-spacing:-.035em}}
header>span{{display:block;font-weight:650;color:#416458;letter-spacing:.09em;margin:0 0 9px}}p{{margin:10px 0 18px;max-width:83ch}}
video{{display:block;width:100%;border-radius:8px;background:#142322;box-shadow:0 9px 30px #25342e22}}
nav,.downloads{{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}}button,.downloads a{{font:inherit;background:transparent;border:1px solid #c1c5b7;padding:5px 13px;cursor:pointer;border-radius:5px;color:#264d43;text-decoration:none}}button b{{font:600 .88em monospace;margin-right:5px}}button:hover,.downloads a:hover{{background:#dae2d7}}
section{{margin:38px 0}}h2{{font-size:clamp(23px,3vw,31px);line-height:1.35}}.metrics,.gallery{{display:grid;gap:18px;margin-top:16px}}.metrics{{grid-template-columns:repeat(4,1fr);border-block:1px solid #aab7a7;padding:16px 0}}.metrics div{{display:grid}}.metrics strong{{font-size:clamp(23px,3.2vw,38px);line-height:1.2}}.metrics span,figcaption{{color:#425448}}.gallery{{grid-template-columns:repeat(2,1fr)}}img{{width:100%;display:block;border-radius:4px}}figcaption{{margin-top:8px}}figcaption strong{{color:#1c342c;margin-right:12px}}footer{{border-top:1px solid #afbbac;padding:22px 0 38px;color:#425448}}a{{color:#1d5e49}} @media(max-width:600px){{.gallery{{grid-template-columns:1fr}}.metrics{{grid-template-columns:1fr 1fr}}header{{margin-top:24px}}}}
</style><main><header><span>Fly2Twin / Phase VIII</span><h1>重建房间里的机器人巡航</h1>
<p>TurtleBot3 Burger 在 Freiburg1 Room 的局部地板上从静止出发，沿闭环前进、转向并停车。五个机位共同记录一次连续的 Isaac Sim 求解。</p></header>
{featured}<nav aria-label="视频章节">{buttons}</nav>
<section><h2>实验结果</h2><div class="metrics">{values}</div><p>物理步频 120 Hz，原生相机采样 {capture['native_capture_fps']} Hz。点选时间可直接查看对应镜头。地图净距按车体包络至障碍或未知区的距离计算。</p></section>
<section><h2>重建与装配</h2><div class="gallery">{cards}</div></section>{technical}
<section><h2>复现与下载</h2><p>解压 USD 工程，在 Isaac Sim 5.0.0 中打开 <code>robot_patrol_real_scene.usda</code>。复现说明包含冷启动、控制、录制与核验命令。</p><div class="downloads">{downloads}</div></section>
<footer>场景数据由 J. Sturm 等人采集，使用 TUM RGB-D Benchmark 的 Freiburg1 Room（CC BY 3.0）。机器人 STL 来自 ROBOTIS TurtleBot3（Apache-2.0）。<br><a href="https://cvg.cit.tum.de/data/datasets/rgbd-dataset">TUM 数据集</a> · <a href="https://github.com/ROBOTIS-GIT/turtlebot3/tree/90a68bd2e3c61c12966779da89d8eeaec82730e9">ROBOTIS 固定版本</a></footer>
</main><script>const v=document.getElementById('main');document.querySelectorAll('[data-time]').forEach(b=>b.onclick=()=>{{v.currentTime=Number(b.dataset.time);v.play().catch(()=>{{}})}})</script></html>"""
    (folder / "index.html").write_text(markup, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
