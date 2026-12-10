"""Pair original footage with a measured XY plot and the matching 120 Hz solver row."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(run, movie, output, ffmpeg):
    validation = json.loads((run / "physics_validation.json").read_text())
    capture = json.loads((run / "capture_receipt.json").read_text())
    with (run / capture["trajectory_file"]).open() as f:
        rows = list(csv.DictReader(f))
    ledger = [json.loads(line) for line in (run / capture["frame_ledger_file"]).read_text().splitlines()]
    with np.load(run / "costmaps_before_after.npz") as data:
        grid = data["state_before"]
        origin = data["grid_origin_xy_m"]
        cell = float(data["resolution_m"])
    fig = Image.new("RGB", (480, 720), "#172328")
    draw = ImageDraw.Draw(fig)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title, body, small = (ImageFont.truetype(font, n) for n in (26, 18, 15))
    draw.text((26, 23), "TUM Freiburg1 Room", fill="white", font=title)
    draw.text((27, 64), "CPU PhysX   /   local metric map", fill="#bbd6d1", font=body)
    points = np.array(validation["planned_waypoints_xy_m"])
    middle = (points.max(0) + points.min(0)) / 2
    span = max(np.ptp(points, axis=0)) + .55
    def pixel(x, y):
        return (int(240 + (x-middle[0])*400/span), int(302 - (y-middle[1])*400/span))
    def at_map(x, y):
        return np.floor((np.array([x,y])-origin)/cell).astype(int)
    corner = middle - span/2
    begin = np.maximum(0, at_map(*corner))
    end = np.minimum(grid.shape, at_map(*(middle + span/2)) + 1)
    draw.rectangle((40,102,440,502), fill="#3d484d")
    for i in range(begin[0], end[0]):
        for j in range(begin[1], end[1]):
            lo_x, lo_y = origin + cell * np.array([i, j])
            x0, y0 = pixel(lo_x, lo_y + cell)
            x1, y1 = pixel(lo_x + cell, lo_y)
            box = (max(40,x0),max(102,y0),min(440,x1),min(502,y1))
            if box[2] >= box[0] and box[3] >= box[1]:
                color = {0:"#2b4c4e", 1:"#987563"}.get(int(grid[i,j]), "#3d484d")
                draw.rectangle(box, fill=color, outline="#345255")
    planned = [pixel(*p) for p in points]
    draw.line(planned, fill="#f4ca61", width=4)
    draw.line((54,478,54+round(.1*400/span),478),width=3,fill="white")
    draw.text((54,454),"10 cm",fill="white",font=small)
    draw.text((27,515),"Plan",fill="#f4ca61",font=body)
    draw.text((104,515),"PhysX trail",fill="#8cf9eb",font=body)
    draw.text((273,515),"Heading",fill="#ff974d",font=body)
    command = [ffmpeg,"-v","error","-n","-i",str(movie),"-f","rawvideo","-pix_fmt","rgb24",
               "-s","480x720","-r",str(capture["native_capture_fps"]),"-i","pipe:0",
               "-filter_complex","[0:v]scale=1280:720,setsar=1[v];[1:v]fps=30[p];[v][p]hstack=shortest=1",
               "-an","-c:v","libx264","-threads","4","-crf","18","-preset","fast",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        prev = None
        for frame in ledger:
            row = rows[frame["tick"]]
            assert int(row["tick"]) == frame["tick"] and float(row["t_s"]) == frame["t_s"]
            x, y = pixel(float(row["x_m"]), float(row["y_m"]))
            if prev is not None:
                draw.line([prev,(x,y)], fill="#8cf9eb", width=2)
            prev = x,y
            canvas = fig.copy()
            overlay = ImageDraw.Draw(canvas)
            yaw = float(row["yaw_rad"])
            overlay.ellipse((x-5,y-5,x+5,y+5),fill="white")
            overlay.line([(x,y),(x+17*math.cos(yaw),y-17*math.sin(yaw))],fill="#ff974d",width=4)
            info = [f'{frame["t_s"]:05.2f} s    |    tick {frame["tick"]}    |    {row["phase"]}',
                    f'Speed  {float(row["speed_m_s"]):.3f} m/s',
                    f'Wheel L / R   {float(row["left_wheel_rad_s"]):+.2f} / {float(row["right_wheel_rad_s"]):+.2f} rad/s',
                    f'Ground reaction  {float(row["floor_force_N"]):.2f} N']
            for i, line in enumerate(info):
                overlay.text((27,554+35*i),line,font=body,fill="white")
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        status = proc.wait()
    if status:
        raise RuntimeError(f"FFmpeg exited with {status}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("run","movie","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--ffmpeg",default="ffmpeg")
    a = p.parse_args()
    render(a.run,a.movie,a.output,a.ffmpeg)
