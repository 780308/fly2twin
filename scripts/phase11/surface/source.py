"""Select a single visible training source per face using robust RGB overlap agreement."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d

from scripts.phase9.visual.input_data import Survey
from scripts.phase10.display.layout import project, tile
from scripts.phase10.display.package import build as build_usd
from scripts.phase11.surface.atlas import REPO, checked, identity, read, write


def collect(survey, mesh, centers, triangles, normals, selected):
    shape = (len(selected), len(centers))
    scores = np.zeros(shape, dtype='f2')
    colors = np.zeros((*shape, 3), dtype='u1')
    agreement_support = np.zeros(shape, dtype=bool)
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    K = survey.K.astype('f4')
    for slot, frame in enumerate(selected):
        if frame not in survey.train_set:
            raise ValueError(f'Non-training texture source: {frame}')
        pose = survey.rgb_poses[frame].astype('f4')
        uv, depth = project(centers, pose, K)
        valid = (depth > .25) & (uv[:, 0] > 3) & (uv[:, 0] < 636) & (uv[:, 1] > 3) & (uv[:, 1] < 476)
        faces = np.flatnonzero(valid)
        x, y = np.rint(uv[faces]).astype(int).T
        measured, _ = survey.registered_depth(frame, 640, 480)
        rays = survey.native_rays @ pose[:3, :3].T
        cast = np.concatenate([np.broadcast_to(pose[:3, 3], rays.shape), rays], axis=-1)
        hit = scene.cast_rays(o3d.core.Tensor(cast), nthreads=2)['t_hit'].numpy()
        good = (np.abs(measured[y, x] - depth[faces]) <= .065) & (np.abs(hit[y, x] - depth[faces]) <= .05)
        faces = faces[good]
        corners, z = project(triangles[faces], pose, K)
        inside = ((corners[..., 0] >= .5) & (corners[..., 0] < 638.5) &
                  (corners[..., 1] >= .5) & (corners[..., 1] < 478.5) & (z > .2)).all(axis=1)
        faces = faces[inside]
        direction = pose[:3, 3] - centers[faces]
        cosine = np.abs(np.sum(direction * normals[faces], axis=1)) / np.linalg.norm(direction, axis=1)
        rgb = survey.rgb(frame)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sharp = np.clip(cv2.Laplacian(gray, cv2.CV_32F).std() / 16, .5, 1.5)
        scores[slot, faces] = np.where(cosine >= .12, sharp * cosine / depth[faces]**2, 0)
        faces = faces[scores[slot, faces] > 0]
        x, y = np.rint(uv[faces]).astype(int).T
        colors[slot, faces] = rgb[y, x]
        neighbors = np.stack([measured[y, x-1], measured[y, x+1], measured[y-1, x], measured[y+1, x]], axis=-1)
        # Only stable, measured neighborhoods may vote for the robust appearance reference.
        # The original visibility gates and fallback remain in force for every candidate.
        agreement_support[slot, faces] = (np.abs(neighbors - measured[y, x, None]) < .04).all(axis=-1)
        if slot % 20 == 0:
            print(f'Training visibility screened {slot+1}/{len(selected)}', flush=True)
    return scores, colors, agreement_support


def assignments(scores, patches, area):
    labels = scores.argmax(axis=0)
    best = scores.max(axis=0)
    votes = np.array([np.bincount(patches, weights=area * (labels == i), minlength=patches.max() + 1)
                      for i in range(scores.shape[0])])
    preferred = votes.argmax(axis=0)[patches]
    use_patch = scores[preferred, np.arange(len(labels))] >= .70 * best
    labels = np.where(use_patch, preferred, labels).astype('i2')
    labels[best == 0] = -1
    return labels


def rescored(scores, colors, agreement_support):
    counts = agreement_support.sum(axis=0)
    active = np.flatnonzero(counts >= 3)
    adjusted = scores.astype('f4')
    for subset in np.array_split(active, max(1, int(np.ceil(len(active) / 10000)))):
        observed = colors[:, subset].astype('f4')
        votes = np.where(agreement_support[:, subset, None], observed, np.nan)
        med = np.nanmedian(votes, axis=0)
        deviation = np.abs(observed - med[None]).mean(axis=-1)
        adjusted[:, subset] *= np.maximum(.30, np.exp(-deviation / 32.))
    return adjusted, counts


def remap(labels, originals, selected, poses, K, triangles):
    uv = originals.copy()
    for slot, frame in enumerate(selected):
        faces = labels == slot
        p, z = project(triangles[faces], poses[frame].astype('f4'), K.astype('f4'))
        left, top, width, height = tile(slot)
        if not ((p[..., 0] >= .5) & (p[..., 0] < 638.5) & (p[..., 1] >= .5) &
                (p[..., 1] < 478.5) & (z > .2)).all():
            raise ValueError(f'New source UV goes beyond visible corners for frame {frame}')
        # Historical same-resolution correspondence and USD V flip.
        uv[faces] = ((p + .5) * (width / 640) + [left, top]) / 4096
        uv[faces, ..., 1] = 1 - uv[faces, ..., 1]
        if 480 * width != 640 * height:
            raise ValueError(f'Source tile aspect ratio changed for slot {slot}')
    return uv


def run(work, root):
    clock = perf_counter()
    protocol_path = REPO / 'study/phase11/protocol.json'
    protocol = read(protocol_path)
    baseline = read(REPO / 'study/phase11/baseline.json')
    if not root.is_relative_to(work / protocol['run'] / 'surface'):
        raise ValueError('Candidate output must stay under the new run surface directory')
    layout_file = work / baseline['surface']['layout']['path']
    mesh_file = work / baseline['surface']['mesh']['path']
    surveys = mesh_file.parent
    base_protocol = REPO / 'study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json'
    shared = {'layout': checked(layout_file, baseline['surface']['layout']['sha256']),
              'geometry': checked(mesh_file, baseline['surface']['mesh']['sha256']),
              'survey': checked(surveys / 'survey.npz', protocol['data']['survey_sha256']['survey.npz']),
              'protocol': identity(protocol_path)}
    print({'geometry': str(mesh_file), 'layout': str(layout_file), 'survey': str(surveys), 'output': str(root)}, flush=True)
    survey = Survey(surveys, read(base_protocol))
    with np.load(layout_file, allow_pickle=False) as info:
        layout = dict(info)
    mesh = o3d.io.read_triangle_mesh(str(mesh_file))
    if not np.array_equal(np.asarray(mesh.triangles), layout['faces']):
        raise ValueError('Face order changed')
    selected = layout['selected']
    triangles = np.asarray(mesh.vertices).astype('f4')[layout['faces']]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    _, patches = np.unique(np.floor(centers / .12).astype('i4'), axis=0, return_inverse=True)
    scores, colors, support = collect(survey, mesh, centers, triangles, normals, selected)
    area = layout['area_m2']
    original = layout['labels']
    reproduced = assignments(scores.astype('f4'), patches, area)
    mismatches = int((original != reproduced).sum())
    if mismatches:
        path = root / 'C-source_reproduction_failure.json'
        write(path, {'c0_source_labels_mismatch_n': mismatches, 'faces': len(original), 'inputs': shared})
        raise ValueError(f'C0 source label control mismatches {mismatches} faces, see {path}')
    adjusted, counts = rescored(scores, colors, support)
    labels = assignments(adjusted, patches, area)
    if not np.array_equal(labels >= 0, original >= 0):
        raise ValueError('C-source changes which faces have source texture')
    visible = labels >= 0
    changed = labels != original
    if not (scores[labels[visible], np.flatnonzero(visible)] > 0).all() or np.any(changed & ~visible):
        raise ValueError('New label selects an occluded or unsupported source')
    layout['labels'] = labels
    # Preserve the original UV values where the assignment did not change.
    uv = remap(labels, layout['uv'], selected, survey.rgb_poses, survey.K, triangles)
    uv[~changed] = layout['uv'][~changed]
    layout['uv'] = uv
    mapping = root / 'C-source_layout'
    mapping.mkdir()
    destination = mapping / 'layout.npz'
    np.savez_compressed(destination, **layout)
    changes = {'reproduced_C0_labels': len(original), 'active_consensus_faces': int((counts >= 3).sum()),
               'changed_faces': int(changed.sum()), 'changed_area_m2': float(area[changed].sum()),
               'assigned_faces': int(visible.sum()), 'assigned_area_m2': float(area[visible].sum()),
               'changed_faces_old_full_to_half': int((changed & (original < 30) & (labels >= 30)).sum()),
               'changed_faces_old_half_to_full': int((changed & (original >= 30) & (labels < 30)).sum())}
    hist = layout_file.parent.parent
    arms = {'M-RGB': 'M-RGB', 'H2': 'M-GS-new', 'R0': 'M-GS-old'}
    for arm, name in arms.items():
        out = root / arm / 'C-source'
        out.mkdir(parents=True)
        package = out / f'C-source-{arm}'
        base = hist / name
        texture = base / 'appearance.png'
        tex_id = checked(texture, read(base / 'package_receipt.json')['sha256']['appearance.png'])
        build_usd(base, destination, texture, package)
        if identity(package / 'appearance.png')['sha256'] != tex_id['sha256']:
            raise ValueError('C-source unexpectedly modified the atlas texels')
        record = {'operation': 'C-source', 'arm': arm, 'inputs': dict(shared, texture=tex_id),
                  'layout': identity(destination), 'texture': identity(package / 'appearance.png'),
                  'scene': identity(package / 'scene.usda'), 'package': identity(package / 'package_receipt.json'),
                  'changes': changes, 'seconds_since_start': perf_counter() - clock,
                  'method': 'Reproduce original 102-camera Phase X assignment and center/depth gates exactly. '
                            'Keep existing 12 cm / 70% patch smoothing and fixed atlas slots. Multiply valid '
                            'face/view quality by max(0.30,exp(-mean_abs_RGB_difference/32)) where at least three '
                            'depth-continuous visible training photos vote on a per-face RGB median. A single '
                            'source still supplies each triangle. Shared RGB-selected mapping for RGB, H2 and R0.'}
        write(out / 'manifest.json', record)
        print({'arm': arm, 'changes': changes, 'scene': str(package)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.work.resolve(), args.output.resolve())
