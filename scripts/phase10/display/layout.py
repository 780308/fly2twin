"""Freeze a common projective UV atlas using only the 362 training RGB-D pairs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.phase9.visual.input_data import Survey, digest


def tile(slot):
    if slot < 30:
        return (slot % 6)*644+2, (slot // 6)*484+2, 640, 480
    j = slot - 30
    return (j % 12)*324+2, 2420+(j // 12)*244+2, 320, 240


def project(xyz, pose, K):
    p = (xyz - pose[:3, 3]) @ pose[:3, :3]
    z = p[..., 2]
    uv = p[..., :2] / np.maximum(z[..., None], .001)
    return uv * np.diag(K)[:2] + K[:2, 2], z


def run(survey_dir, config, out, *, raw=None):
    # Tile coordinates are also used in the separate CUDA rendering environment.
    import open3d as o3d

    out.mkdir(parents=True, exist_ok=True)
    survey = Survey(survey_dir, json.loads(config.read_text()))
    if raw is not None:
        survey.root = raw.resolve()
    mesh_file = survey_dir / 'registered_rgbd_tsdf.ply'
    mesh = o3d.io.read_triangle_mesh(str(mesh_file))
    vertices = np.asarray(mesh.vertices).astype('f4')
    faces = np.asarray(mesh.triangles)
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    size = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(size[:, None], 1e-12)
    area = size.astype('f8') / 2
    scores = np.zeros((len(survey.train), len(faces)), dtype='float16')
    scene = o3d.t.geometry.RaycastingScene(nthreads=3)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    K = survey.K.astype('f4')
    for ordinal, frame in enumerate(survey.train):
        pose = survey.rgb_poses[frame].astype('f4')
        uv, depth = project(centers, pose, K)
        valid = (depth > .25) & (uv[:, 0] > 3) & (uv[:, 0] < 636) & (uv[:, 1] > 3) & (uv[:, 1] < 476)
        ids = np.flatnonzero(valid)
        lookup = np.rint(uv[ids]).astype(int)
        x, y = lookup.T
        measured, _ = survey.registered_depth(frame, 640, 480)
        rays = survey.native_rays @ pose[:3, :3].T
        cast = np.concatenate([np.broadcast_to(pose[:3, 3], rays.shape), rays], axis=-1)
        hit = scene.cast_rays(o3d.core.Tensor(cast), nthreads=3)['t_hit'].numpy()
        good = (abs(measured[y, x] - depth[ids]) <= .065) & (abs(hit[y, x] - depth[ids]) <= .05)
        ids = ids[good]
        # Only assign a triangle when all three projected corners fit in its source tile.
        corners, z = project(triangles[ids], pose, K)
        inside = ((corners[..., 0] >= .5) & (corners[..., 0] < 638.5) &
                  (corners[..., 1] >= .5) & (corners[..., 1] < 478.5) & (z > .2)).all(axis=1)
        ids = ids[inside]
        view = pose[:3, 3] - centers[ids]
        cosine = np.abs(np.sum(view * normals[ids], axis=1)) / np.linalg.norm(view, axis=1)
        gray = cv2.cvtColor(survey.rgb(frame), cv2.COLOR_RGB2GRAY)
        sharp = np.clip(cv2.Laplacian(gray, cv2.CV_32F).std() / 16, .5, 1.5)
        scores[ordinal, ids] = np.where(cosine >= .12, sharp * cosine / depth[ids]**2, 0)
        if ordinal % 40 == 0:
            print('registered and ray tested', ordinal + 1, flush=True)
    # Fit 30 full and 72 half-size views into one 4096 texture. Select by surface-area gain and quality.
    # Greedy selection uses an area-weighted fixed sample. The final assignments use every face.
    rng = np.random.default_rng(42)
    sample = rng.choice(len(faces), size=14000, replace=True, p=area/area.sum())
    candidate = scores[:, sample].astype('f4')
    candidate = np.where(candidate > 0, 1 + np.minimum(candidate, 4) * .25, 0)
    picked = []
    current = np.zeros(len(sample), dtype='f4')
    for _ in range(min(102, len(survey.train))):
        gain = np.maximum(candidate - current, 0).sum(axis=1)
        gain[picked] = -1
        index = int(np.argmax(gain))
        picked.append(index)
        current = np.maximum(current, candidate[index])
    selected_scores = scores[picked].astype('f4')
    labels = np.argmax(selected_scores, axis=0)
    best = selected_scores.max(axis=0)
    # Prefer a shared source for nearby faces when its own visibility and quality remain adequate.
    _, patches = np.unique(np.floor(centers/.12).astype('i4'), axis=0, return_inverse=True)
    votes = np.array([np.bincount(patches, weights=area*(labels == i), minlength=patches.max()+1)
                      for i in range(len(picked))])
    preferred = votes.argmax(axis=0)[patches]
    switch = selected_scores[preferred, np.arange(len(faces))] >= .70*best
    labels = np.where(switch, preferred, labels)
    supported = scores.max(axis=0) > 0
    assigned = best > 0
    labels[~assigned] = -1
    uv = np.zeros((len(faces), 3, 2), dtype='f4')
    atlas = np.zeros((4096, 4096, 3), dtype='uint8')
    counts = []
    for slot, ordinal in enumerate(picked):
        frame = int(survey.train[ordinal])
        selected = labels == slot
        pixels, _ = project(triangles[selected], survey.rgb_poses[frame].astype('f4'), K)
        left, top, w, h = tile(slot)
        # Half-pixel maps the camera pixel centre to the texture texel centre, flip USD v.
        uv[selected] = ((pixels + .5)*(w/640) + [left, top])/4096
        rgb = cv2.copyMakeBorder(survey.rgb(frame, w, h), 2, 2, 2, 2, cv2.BORDER_REPLICATE)
        atlas[top-2:top+h+2, left-2:left+w+2] = rgb
        counts.append(dict(frame=frame, slot=slot, triangles=int(selected.sum()),
                           assigned_area_m2=float(area[selected].sum())))
    # Fill unassigned faces from original TSDF colors in the unused bottom strip.
    fallback = np.flatnonzero(~assigned)
    idx = np.arange(len(fallback))
    col = idx % 4096
    row = idx // 4096 + 3886
    if len(row) and row[-1] >= 4096:
        raise ValueError('fallback color strip exceeded')
    atlas[row, col] = np.rint(255*np.asarray(mesh.vertex_colors)[faces[fallback]].mean(axis=1)).astype('u1')
    uv[fallback] = np.stack([col+.5, row+.5], axis=1)[:, None, :]/4096
    uv[..., 1] = 1-uv[..., 1]
    if not cv2.imwrite(str(out/'rgb.png'), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not write RGB atlas to {out}')
    np.savez_compressed(out/'layout.npz', uv=uv, labels=labels.astype('i2'), supported=supported,
                        selected=survey.train[picked], area_m2=area, faces=faces)
    report = dict(slot_capacity=102, mesh_sha256=digest(mesh_file), layout_sha256=digest(out/'layout.npz'),
                  views_considered=len(survey.train), selected=counts, faces=len(faces),
                  total_area_m2=float(area.sum()), observed_area_m2=float(area[supported].sum()),
                  assigned_area_m2=float(area[assigned].sum()), observed_fraction=float(area[assigned].sum()/area[supported].sum()),
                  atlas_resolution=[4096,4096], criterion='registered measured z +-6.5 cm, mesh first hit +-5 cm, incidence cosine >= .12, quality=global sharpness*cosine/z^2',
                  seam_rule='single source per face; 12 cm shared patches when own score >=70% local best; two-pixel tile gutters',
                  fallback='unassigned faces use fixed mean TSDF vertex RGB; no per-arm replacement of low alpha')
    (out/'layout.json').write_text(json.dumps(report, indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('selected',)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('survey', 'protocol', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.survey, args.protocol, args.out)
