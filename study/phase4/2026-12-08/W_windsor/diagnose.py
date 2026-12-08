"""Measure the archived 2623 image chain on aligned camera rays."""
import csv
import json
from pathlib import Path
from shutil import copyfile
import sys

import cv2
import numpy as np

FID, PTS = 2623, 1342976
# Half-open boxes in the undistorted 1253×704 image, in x,y order.
BOXES = {
    "road-grass": (73, 132, 356, 307),
    "distant-trees": (0, 3, 345, 132),
    "distant-ground": (427, 30, 837, 141),
    "silo-edge": (541, 146, 749, 370),
    "near-ground": (778, 429, 1198, 667),
}


def read(path):
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise FileNotFoundError(path)
    return rgb


def save(path, arr):
    if not cv2.imwrite(str(path), arr):
        raise OSError(path)


def resize(rgb, size, method=cv2.INTER_AREA):
    return cv2.resize(rgb, size, interpolation=method)


def label(rgb, title):
    panel = cv2.copyMakeBorder(rgb, 29, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def metric_rows(images, boxes, reference):
    rows = []
    for region, (x0, y0, x1, y1) in boxes.items():
        ref = reference[y0:y1, x0:x1].astype("f4")
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        def gradient(im):
            return np.hypot(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
        ref_gradient = gradient(ref_gray)
        is_edge = ref_gradient >= np.quantile(ref_gradient, .9)
        for name, rgb in images.items():
            sample = rgb[y0:y1, x0:x1].astype("f4")
            gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            grad = gradient(gray)
            rows.append(dict(region=region, stage=name, pixels=gray.size,
                             laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                             edge_strength_ratio=float(grad[is_edge].mean()/ref_gradient[is_edge].mean()),
                             edge_gradient_correlation=float(np.corrcoef(grad.ravel(), ref_gradient.ravel())[0, 1]),
                             mean_absolute_rgb=float(np.abs(sample-ref).mean())))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def undistortion_edge_rows(jpeg, undistorted, source_coordinates):
    # Pull the source-gradient covector back through the calibrated radial warp.
    # Nearest sampling of the vector avoids applying RGB bilinear interpolation
    # before this estimate of how strong an edge was on the original JPEG.
    x_source, y_source = source_coordinates
    dx_dy, dx_dx = np.gradient(x_source)
    dy_dy, dy_dx = np.gradient(y_source)
    gray = cv2.cvtColor(jpeg.astype("f4"), cv2.COLOR_BGR2GRAY)
    sx = cv2.remap(cv2.Sobel(gray, cv2.CV_32F, 1, 0), x_source, y_source, cv2.INTER_NEAREST)
    sy = cv2.remap(cv2.Sobel(gray, cv2.CV_32F, 0, 1), x_source, y_source, cv2.INTER_NEAREST)
    source_edges = np.hypot(sx*dx_dx+sy*dy_dx, sx*dx_dy+sy*dy_dy)
    gray = cv2.cvtColor(undistorted.astype("f4"), cv2.COLOR_BGR2GRAY)
    result_edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    rows = []
    for name, (x0, y0, x1, y1) in BOXES.items():
        source = source_edges[y0:y1, x0:x1]
        target = result_edges[y0:y1, x0:x1]
        is_edge = source >= np.quantile(source, .9)
        rows.append(dict(region=name, pixels=int(source.size),
                         estimated_undistorted_gradient_retention=float(target[is_edge].mean()/source[is_edge].mean()),
                         gradient_correlation=float(np.corrcoef(source.ravel(), target.ravel())[0, 1])))
    return rows


def main(source, out, figures):
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    raw_path = out / "2623-raw-4k.png"
    if not raw_path.exists():
        import av

        with av.open(str(source / "windsor.mp4")) as video:
            track = video.streams.video[0]
            video.seek(PTS, stream=track)
            frame = next(f for f in video.decode(track) if f.pts >= PTS)
            if frame.pts != PTS or (frame.width, frame.height) != (3840, 2160):
                raise ValueError("The decoded source frame does not match the frozen PTS")
            save(raw_path, frame.to_ndarray(format="bgr24", src_colorspace="ITU709",
                                            src_color_range="MPEG", dst_color_range="JPEG"))
    raw = read(raw_path)
    selected_path = source / "extract/frames_sfm/02623.jpg"
    undistorted_path = source / "camera/undistorted/images/02623.jpg"
    render_path = source / "asset/evaluation/ply/2623.png"
    jpeg = read(selected_path)
    und = read(undistorted_path)
    render = read(render_path)
    native = (und.shape[1], und.shape[0])
    calibration = json.loads((source / "camera/calibrations.json").read_text())
    f, cx, cy, k = calibration["source"][0]["params"]
    fx, fy, ux, uy = calibration["pinhole"][0]["params"]

    def maps(size, source_sampling):
        # The COLMAP principal points use an edge origin. OpenCV remap uses integer centers.
        x, y = np.meshgrid((np.arange(size[0])+.5)*native[0]/size[0],
                           (np.arange(size[1])+.5)*native[1]/size[1])
        x, y = (x-ux)/fx, (y-uy)/fy
        factor = 1+k*(x*x+y*y)
        return ((source_sampling*(f*x*factor+cx)-.5).astype("f4"),
                (source_sampling*(f*y*factor+cy)-.5).astype("f4"))

    raw_high = cv2.remap(raw, *maps((native[0]*3, native[1]*3), 3), cv2.INTER_LANCZOS4)
    raw_common = resize(raw_high, native)
    jpeg_coordinates = maps(native, 1)
    jpeg_common = cv2.remap(jpeg, *jpeg_coordinates, cv2.INTER_LINEAR)
    target = resize(und, (512, 288))
    target1024 = resize(und, (1024, 576))
    common = {
        "4K_ray_matched": raw_common, "selected_JPEG_ray_matched": jpeg_common, "undistorted_JPEG": und,
        "target_1024": resize(target1024, native, cv2.INTER_LINEAR),
        "target_512": resize(target, native, cv2.INTER_LINEAR),
        "render_2k_512": resize(render, native, cv2.INTER_LINEAR),
    }
    write_csv(figures / "w0-local-metrics.csv", metric_rows(common, BOXES, und))
    write_csv(figures / "w0-undistortion-edge-metrics.csv", undistortion_edge_rows(jpeg, und, jpeg_coordinates))
    for filename, path in {"2623-selected.jpg": selected_path, "2623-undistorted.jpg": undistorted_path,
                           "2623-render-512.png": render_path}.items():
        copyfile(path, out / filename)
    for filename, arr in {"2623-target-512.png": target, "2623-raw-undistorted-4k.png": raw_high}.items():
        save(out / filename, arr)
    err = np.abs(target.astype("f4")-render).mean(2)
    heat = cv2.applyColorMap(np.minimum(err * 4, 255).astype("u1"), cv2.COLORMAP_INFERNO)
    save(out / "2623-error.png", heat)
    save(figures / "w0-2623-heldout.jpg", np.hstack([label(im, name) for im, name in [
        (target, "512 RGB target | held out"), (render, "Historical 2k reopened Gaussian PLY"),
        (heat, "Mean absolute channel error x4 | clip 255")]]))
    stage_panels = [label(resize(im, (420, 236)), name) for im, name in [
        (raw, "4K capture | PTS 1342976"), (jpeg, "Selected JPEG | 1280x720"), (und, "Undistorted JPEG | 1253x704"),
        (target, "Holdout target | 512x288"), (render, "Reopened 2k render | 512x288"), (heat, "RGB absolute error x4")]]
    save(figures / "w0-2623-stages.jpg", np.vstack([np.hstack(stage_panels[:3]), np.hstack(stage_panels[3:])]))
    roi_map = und.copy()
    crop_rows = []
    for name, (x0, y0, x1, y1) in BOXES.items():
        cv2.rectangle(roi_map, (x0, y0), (x1-1, y1-1), (0, 225, 255), 2)
        cv2.putText(roi_map, name, (x0+4, y1-9), cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 225, 255), 2, cv2.LINE_AA)
        samples = [raw_high[3*y0:3*y1, 3*x0:3*x1], jpeg_common[y0:y1, x0:x1], und[y0:y1, x0:x1],
                   common["target_1024"][y0:y1, x0:x1], common["target_512"][y0:y1, x0:x1],
                   common["render_2k_512"][y0:y1, x0:x1]]
        size = (270, round(270*(y1-y0)/(x1-x0)))
        crop_rows.append(np.hstack([label(resize(im, size, cv2.INTER_LINEAR), tag) for im, tag in
                                   zip(samples, [name+" | 4K", "Selected, aligned", "Undistorted",
                                                 "1024 target", "512 target", "2k 512 render"])]))
    save(figures / "w0-2623-roi-map.jpg", roi_map)
    save(figures / "w0-2623-roi-detail.jpg", np.vstack(crop_rows))

    with (source / "asset/evaluation/ply/views.csv").open() as file:
        archived = sorted(csv.DictReader(file), key=lambda row: float(row["psnr"]))
    ranking = []
    for i, row in enumerate(archived, 1):
        fid = int(row["frame_id"])
        gt = resize(read(source / f"camera/undistorted/images/{fid:05d}.jpg"), (512, 288))
        pred = read(source / f"asset/evaluation/ply/{fid}.png")
        delta = (gt.astype("f4")-pred)/255
        squares = np.square(delta).mean(2)
        high = (squares.ravel() >= np.quantile(squares, .9)).reshape(squares.shape)
        ranking.append(dict(rank=i, **row, png_psnr=float(-10*np.log10(squares.mean())),
                            top_quarter_mse=float(squares[:72].mean()),
                            bottom_3q_mse=float(squares[72:].mean()),
                            highest_decile_squared_error_share=float(squares[high].sum()/squares.sum())))
    write_csv(figures / "w0-all-22-rank.csv", ranking)
    audit = dict(frame_id=FID, pts=PTS, time_base="1/12288", boxes_undistorted_xyxy=BOXES,
                 common_grid=native, target_downsample="OpenCV INTER_AREA from actual prepared JPEG",
                 raw_alignment="3x ray grid via radial forward projection, Lanczos4; area to 1253x704 for metrics",
                 selected_alignment="same radial forward projection, bilinear; reference is actual COLMAP undistorted JPEG",
                 comparison_resize="linear expansion of 512/1024 to common native grid, for local diagnostic only",
                 undistortion_source_center_xy_bounds=[[float(m.min()), float(m.max())] for m in maps(native, 1)],
                 historical_test_count=len(ranking))
    (figures / "w0-method.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
