"""Encode the S20 fixed-camera comparison reel from the offline review assets."""

from itertools import repeat

from PIL import ImageDraw

from presentation_video import (
    BG, EDGE, FPS, GREEN, MUTED, PANEL, SIZE, TEXT, WARM, callout, encode, executable,
    font, header, panel, paste,
)


TEST = "#a6c8ef"
REMOVED = "#ce8dcb"
COLORS = {"shared": GREEN, "added": WARM, "removed": REMOVED, "test": TEST}


def heading(data, title, subtitle):
    scene = {"name": "S20 · outdoor1", "run": data["coverage"]["id"]}
    return header(scene, title, subtitle)


def score_line(draw, xy, label, value, color=TEXT, size=21):
    x, y = xy
    draw.text((x, y), label, font=font(size), fill=MUTED)
    draw.text((x, y + size + 5), value, font=font(size + 6, True), fill=color)


def change(before, after, places, scale=1):
    return f"{before * scale:.{places}f} → {after * scale:.{places}f}"


def cover(data, destination):
    image = heading(data, "S20 补覆盖重训", "两轮模型 · 同一组冻结相机 · 8 个固定视角")
    draw = ImageDraw.Draw(image)
    first, second = data["baseline"], data["coverage"]
    score_line(draw, (48, 220), "训练影像", f"{first['train_count']} → {second['train_count']} 帧")
    score_line(draw, (48, 314), "带深度训练视角", f"{first['depth_count']} → {second['depth_count']} 帧")
    score_line(draw, (48, 408), "高斯训练步数", f"{first['steps']:,} → {second['steps']:,} 步")
    preview = data["frames"][0]
    box = panel(image, (430, 180, 802, 445), f"真实 RGB · {preview['name']}")
    paste(image, destination, preview["images"]["rgb"], box)
    callout(image, "保留评价影像、位姿、内参与有效像素域。")
    return image


def trajectory(data):
    route = data["route"]
    subtitle = (f"共用 {route['shared']} 帧 · 新增 {route['added']} 帧（{route['added_depth']} 帧有深度）"
                f" · 仅首轮 {route['removed']} 帧")
    image = heading(data, "训练相机覆盖", subtitle)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((48, 185, 1232, 628), radius=8, fill=PANEL, outline=EDGE, width=2)
    x_axis, y_axis = route["axes"]
    points = route["points"]
    x_data = [point["xyz"][x_axis] for point in points]
    y_data = [point["xyz"][y_axis] for point in points]
    x_mid = (min(x_data) + max(x_data)) / 2
    y_mid = (min(y_data) + max(y_data)) / 2
    scale = min(1060 / max(max(x_data) - min(x_data), 1e-12), 272 / max(max(y_data) - min(y_data), 1e-12))
    for x in range(122, 1226, 100):
        draw.line((x, 219, x, 505), fill=EDGE)
    for y in range(229, 510, 48):
        draw.line((82, y, 1198, y), fill=EDGE)
    centers = [(640 + scale * (x - x_mid), 364 - scale * (y - y_mid)) for x, y in zip(x_data, y_data)]
    draw.line(centers, fill="#768579", width=2)
    lo, hi = points[0]["id"], points[-1]["id"]
    lanes = {"test": 527, "added": 546, "shared": 564, "removed": 564}
    for y in sorted(set(lanes.values())):
        draw.line((84, y, 1196, y), fill=EDGE, width=1)
    for point, (x, y) in sorted(zip(points, centers), key=lambda item: item[0]["category"] == "test"):
        category = point["category"]
        color = COLORS[category]
        trajectory_t = 84 + 1112 * (point["id"] - lo) / (hi - lo)
        draw.ellipse((trajectory_t - 3, lanes[category] - 3, trajectory_t + 3, lanes[category] + 3), fill=color)
        if category == "test":
            draw.polygon([(x - 5, y), (x, y - 5), (x + 5, y), (x, y + 5)], fill=color)
        else:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    draw.text((84, 574), str(lo), font=font(13), fill=MUTED)
    draw.text((1196, 574), str(hi), anchor="ra", font=font(13), fill=MUTED)
    labels = (("shared", "两轮共用训练"), ("added", "本轮新增训练"), ("removed", "仅首轮训练"), ("test", "固定评价"))
    for i, (key, label) in enumerate(labels):
        x = 84 + i * 188
        draw.ellipse((x, 602, x + 9, 611), fill=COLORS[key])
        draw.text((x + 17, 596), label, font=font(15), fill=TEXT)
    axes = "XYZ"
    callout(image, f"{axes[x_axis]}–{axes[y_axis]} 场景坐标投影 · 下方按源帧编号分布")
    return image


def evaluation(data, frame, index, destination):
    subtitle = f"{frame['name']}  ·  固定评价 {index + 1} / {len(data['frames'])}"
    image = heading(data, "同一相机逐帧对照", subtitle)
    boxes = (
        ("rgb", "真实 RGB", (48, 169, 384, 315)),
        ("baseline", "首轮高斯渲染", (448, 169, 384, 315)),
        ("coverage", "补覆盖重训渲染", (848, 169, 384, 315)),
        ("baseline_error", "首轮误差", (48, 495, 185, 148)),
        ("coverage_error", "重训误差", (248, 495, 185, 148)),
    )
    for key, title, bounds in boxes:
        paste(image, destination, frame["images"][key], panel(image, bounds, title))
    draw = ImageDraw.Draw(image)
    first, second = (frame["scores"][key] for key in ("baseline", "coverage"))
    score_line(draw, (465, 512), "PSNR", change(first["psnr"], second["psnr"], 2) + " dB", size=20)
    score_line(draw, (822, 512), "SSIM", change(first["ssim"], second["ssim"], 3), size=20)
    callout(image, "误差以同一色标显示，黄色区域误差较高。有效域外为黑色。")
    return image


def results(data, destination):
    first, second = (data[key]["mean"] for key in ("baseline", "coverage"))
    image = heading(data, "8 个固定视角均值", "每帧按相同有效像素域计算，再对 8 帧取算术平均。")
    draw = ImageDraw.Draw(image)
    keys = [("PSNR", "psnr", 2, 1, " dB"), ("SSIM", "ssim", 3, 1, "")]
    if data["has_alpha"]:
        keys.append(("α 覆盖", "alpha", 1, 100, "%"))
    for i, (label, key, digits, scale, unit) in enumerate(keys):
        score_line(draw, (48, 214 + i * 105), label, change(first[key], second[key], digits, scale) + unit)
    preview = min(data["frames"], key=lambda frame: frame["scores"]["baseline"]["psnr"])
    box = panel(image, (541, 180, 691, 445), f"本轮渲染 · {preview['name']}")
    paste(image, destination, preview["images"]["coverage"], box)
    callout(image, f"原生查看器可打开本轮 SH{data['coverage']['sh_degree']} 完整模型与点云。")
    return image


def render_video(data, destination, ffmpeg):
    cover_image = cover(data, destination)
    cover_image.save(destination / "poster.jpg", quality=87)
    cards = [(4, cover_image), (6, trajectory(data))]
    cards += [(3, evaluation(data, frame, i, destination)) for i, frame in enumerate(data["frames"])]
    cards.append((4, results(data, destination)))

    def frames():
        for seconds, image in cards:
            yield from repeat(image, seconds * FPS)

    output = destination / "progress.mp4"
    temporary = output.with_name(".progress.mp4")
    args = [
        executable(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0",
        "-an", "-vf", "format=yuv420p", "-c:v", "libx264", "-threads", "3",
        "-preset", "veryfast", "-crf", "19", "-movflags", "+faststart", str(temporary),
    ]
    encode(args, sum(seconds for seconds, _ in cards), frames())
    temporary.replace(output)
    return output
