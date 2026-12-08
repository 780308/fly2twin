"""Connect the frozen Phase IV Windsor pixel to decoded RGB and its Gaussian seed."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import pycolmap
import torch


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(root, trace_path, output, ffmpeg):
    trace = json.loads(trace_path.read_text())
    with (root / "frame_lineage.csv").open() as stream:
        row = next(row for row in csv.DictReader(stream) if int(row["frame_id"]) == trace["frame"])
    jpeg = Path(row["sfm_rgb"])
    pinhole_jpeg = Path(row["prepared_rgb"])
    assert sha(jpeg) == row["sfm_rgb_sha256"]
    assert sha(pinhole_jpeg) == row["prepared_rgb_sha256"]
    cal = json.loads((root / "camera/calibrations.json").read_text())
    pinhole = cal["pinhole"][0]
    source = cal["source"][0]
    sx, sy = np.asarray(pinhole["size"]) / trace["grid"]
    # Resize leaves raster-center positions at i+.5 in COLMAP coordinates.
    pinhole_uv_colmap = (np.asarray(trace["pixel_uv"]) + .5) * [sx, sy]
    pp = np.asarray(pinhole["params"])
    ray = np.r_[(pinhole_uv_colmap - pp[2:]) / pp[:2], 1.]
    np.testing.assert_allclose(ray, trace["ray"], atol=1e-14)
    source_camera = pycolmap.Camera(model=source["model"], width=source["size"][0], height=source["size"][1],
                                    params=source["params"])
    distorted_uv = source_camera.img_from_cam(ray)
    source_width, source_height = 3840, 2160
    raw_uv = distorted_uv * (np.array([source_width, source_height]) / source["size"]) - .5
    u, v = np.rint(raw_uv).astype(int)
    frame = int(row["source_frame_index"])
    raw_video = root / "windsor.mp4"
    rgb = subprocess.check_output([str(ffmpeg), "-v", "error", "-i", str(raw_video), "-map", "0:v:0", "-vf",
                                   f"select=eq(n\\,{frame})", "-frames:v", "1", "-threads", "1",
                                   "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    raster = np.frombuffer(rgb, dtype=np.uint8).reshape(source_height, source_width, 3)
    w, h = trace["grid"]
    with Image.open(pinhole_jpeg) as image:
        u_depth, v_depth = trace["pixel_uv"]
        vggt_rgb = list(image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC).getpixel((u_depth, v_depth)))
        nearest_pin = np.rint(pinhole_uv_colmap - .5).astype(int)
        pinhole_rgb = list(image.convert("RGB").getpixel(tuple(nearest_pin)))
    with Image.open(jpeg) as image:
        nearest_source_jpeg = np.rint(distorted_uv - .5).astype(int)
        jpeg_rgb = list(image.convert("RGB").getpixel(tuple(nearest_source_jpeg)))
    bgr_area = cv2.resize(cv2.imread(str(pinhole_jpeg)), (w, h), interpolation=cv2.INTER_AREA)
    cloud_row = trace["cloud_row"]
    with np.load(root / "fusion/initial.npz") as cloud:
        color = cloud["colors"][cloud_row]
        color_type = str(cloud["colors"].dtype)
    seed = trace["gaussian_seed_row"]
    seed_indices = np.load(root / "asset/train/init_indices.npy")
    assert seed_indices[seed] == cloud_row
    cfg = json.loads((root / "asset/train/config.json").read_text())
    # train() seeds Torch before initialize() draws this first CPU array.
    generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    q = torch.rand(len(seed_indices), 4, generator=generator)[seed].numpy()
    result = dict(frame=frame, pts=int(row["source_pts"]), time_base=row["time_base"], raw_video=str(raw_video),
                  raw_geometry_wh=[source_width, source_height], raw_rgb_nearest_uv=[int(u), int(v)],
                  raw_rgb_nearest_rgb=raster[v, u].tolist(), raw_uv_index=raw_uv.tolist(),
                  sfm_jpeg=row["sfm_rgb"], sfm_jpeg_sha256=row["sfm_rgb_sha256"], sfm_model=source,
                  sfm_uv_colmap=distorted_uv.tolist(), sfm_jpeg_nearest_uv=nearest_source_jpeg.tolist(),
                  sfm_jpeg_nearest_rgb=jpeg_rgb, pinhole_jpeg=row["prepared_rgb"],
                  pinhole_jpeg_sha256=row["prepared_rgb_sha256"], pinhole_model=pinhole,
                  pinhole_uv_colmap=pinhole_uv_colmap.tolist(), pinhole_jpeg_nearest_uv=nearest_pin.tolist(),
                  pinhole_jpeg_nearest_rgb=pinhole_rgb, native_depth_uv=trace["pixel_uv"],
                  native_depth_vggt_rgb_bicubic=vggt_rgb, native_depth_fusion_rgb_area=bgr_area[v_depth,u_depth,::-1].tolist(),
                  cloud_rgb=color.tolist(), cloud_rgb_dtype=color_type, initialization_seed=cfg["seed"],
                  initial_quat_raw_wxyz=q.tolist(), initial_quat_unit_wxyz=(q / np.linalg.norm(q)).tolist(),
                  initial_log_scale_xyz=[float(np.log(trace["initial_sigma"]))] * 3,
                  initial_logit_opacity=float(np.log(.1 / .9)), initial_sh_higher_shape_and_value="15 × 3 zeros")
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windsor", type=Path)
    parser.add_argument("phase4_trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    args = parser.parse_args()
    main(args.windsor, args.phase4_trace, args.output, args.ffmpeg)
