# SPDX-License-Identifier: Apache-2.0
"""Run the native CPU vision loop against the ground-supported outdoor domain."""

import json
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from .flight import ClosedLoop, DepthRenderer, DT, REACH_RADIUS, State
from .outdoor import COLLISION_MARGIN, domain_state

SWEEP_SPACING = .025
OUTCOMES = ('success', 'collision', 'timeout', 'out_of_bounds')


def segment_status(scene, tree, start, stop, margin):
    length = float(np.linalg.norm(stop - start))
    samples = np.linspace(start, stop, max(1, int(np.ceil(length / SWEEP_SPACING))) + 1)
    supported, _, _, active = domain_state(scene, samples)
    distances = tree.query(samples)[0]
    collides = distances < margin
    if len(samples) > 2:
        # An interior sample owns the whole segment half-step around it. The point
        # distance is 1-Lipschitz, so include that half-step in the collision test.
        collides[1:-1] |= distances[1:-1] - length / (2 * (len(samples) - 1)) < margin
    terminal = np.flatnonzero(collides | ~active)
    first = int(terminal[0]) if len(terminal) else None
    result = None
    if first is not None:
        result = 'collision' if collides[first] else 'out_of_bounds'
    return result, float(distances.min()), bool(collides.any()), bool((~active).any()), bool((~supported).any())


def _control_check(scene, tree, start, goal, kind):
    event, clearance, collision, outside, unknown = segment_status(scene, tree, start, goal, COLLISION_MARGIN)
    expected = dict(positive_control=None, collision_control='collision', out_of_bounds_control='out_of_bounds')[kind]
    return dict(expected=expected or 'in_domain_clear', result=event or 'in_domain_clear', pass_check=event == expected,
                min_sampled_clearance_m=clearance, collision=collision, outside=outside, unsupported=unknown)


def _episode(scene, renderer, tree, agent, start, goal, steps, seed, save_depth):
    state = State(agent.dynamics, start, seed)
    loop = ClosedLoop(state, agent.policy)
    margin = float(state.margin[0])
    keys = ('p', 'R', 'v', 'clearance', 'distance', 'collision', 'ceiling_collision', 'outside',
            'ground_supported', 'active_valid', 'above_ground', 'camera_eye', 'camera_R', 'swept_clearance',
            'swept_unsupported')
    rec = {k: [] for k in keys + (('depth',) if save_depth else ())}
    last = np.asarray(start)
    result = 'timeout'
    for step in range(steps):
        p, R, v = state.p[0].numpy().copy(), state.R[0].numpy().copy(), state.v[0].numpy().copy()
        supported, _, height, inside = domain_state(scene, p)
        event, swept_clearance, touched, outside, unknown = segment_status(scene, tree, last, p, margin)
        clearance = float(tree.query(p)[0])
        distance = float(np.linalg.norm(goal - p))
        eye, camera_R = renderer.camera_pose(p, R, margin)
        depth = renderer.render(eye, camera_R)
        values = (p, R, v, clearance, distance, touched, False, outside, bool(supported),
                  bool(inside), float(height), eye, camera_R, swept_clearance, unknown)
        for key, value in zip(keys, values):
            rec[key].append(value)
        if save_depth:
            rec['depth'].append(depth)
        if event is not None or distance <= REACH_RADIUS:
            result = event or 'success'
            break
        if step + 1 < steps:
            loop.advance(depth, goal)
            if not torch.isfinite(state.p).all():
                raise FloatingPointError(f'Non-finite state at step {step + 1}, episode seed {seed}')
            last = p
    return result, margin, {key: np.asarray(values) for key, values in rec.items()}


def evaluate_outdoor(scene, pairs, agent, steps, seed, limit, save_depth, log):
    """Integrate to the first domain event or arrival. Keep the final rendered frame for replay."""
    if steps < 1 or (limit is not None and limit < 1):
        raise ValueError('Expected a positive step count and episode limit')
    torch.set_num_threads(1)
    count = len(pairs['starts']) if limit is None else min(int(limit), len(pairs['starts']))
    starts, goals = pairs['starts'][:count], pairs['goals'][:count]
    kinds = pairs['pair_kind'][:count]
    renderer = DepthRenderer(scene['points'])
    tree = cKDTree(scene['points'])
    episodes, rows = [], []
    begin = time.monotonic()
    for i, (start, goal, kind) in enumerate(zip(starts, goals, kinds)):
        result, margin, rec = _episode(scene, renderer, tree, agent, start, goal, steps, seed + i, save_depth)
        nav = agent.metrics(rec['distance'], rec['collision'], reach_radius=REACH_RADIUS)
        lengths = np.linalg.norm(np.diff(rec['p'], axis=0), axis=1)
        path_length = float(lengths.sum())
        shortest = float(pairs['shortest_lengths'][i])
        ratio = path_length / shortest if np.isfinite(shortest) and shortest > 0 else None
        speeds = np.linalg.norm(rec['v'], axis=1)
        row = dict(index=i, seed=seed + i, pair_kind=str(kind), start=start.tolist(), goal=goal.tolist(),
                   straight_blocked=bool(pairs['straight_blocked'][i]), margin_m=margin, result=result,
                   frames=len(rec['p']), last_time_s=(len(rec['p']) - 1) * DT,
                   success=result == 'success', reached=bool(nav['reached_target']),
                   collision=bool(rec['collision'].any()), out_of_bounds=bool(rec['outside'].any()),
                   ceiling_collision=False, min_clearance_m=float(rec['swept_clearance'].min()),
                   min_goal_distance_m=float(rec['distance'].min()), avg_speed_mps=float(speeds.mean()),
                   peak_speed_mps=float(speeds.max()), path_length_m=path_length, shortest_length_m=shortest if ratio is not None else None,
                   path_over_shortest=ratio, arrival_path_over_shortest=ratio if result == 'success' else None,
                   terminal_ground_supported=bool(rec['ground_supported'][-1]),
                   terminal_above_ground_m=float(rec['above_ground'][-1]))
        if kind != 'qualified':
            row['geometric_control'] = _control_check(scene, tree, start, goal, kind)
        episodes.append(rec)
        rows.append(row)
        log(f'{i:3d} {kind:21s} {result:13s} min clearance {row["min_clearance_m"]:.2f} m, {row["frames"]} frames')
    qualified = [r for r in rows if r['pair_kind'] == 'qualified']
    success = [r for r in qualified if r['success']]
    controls = [r for r in rows if r['pair_kind'] != 'qualified']
    counts = {k: sum(r['result'] == k for r in qualified) for k in OUTCOMES}
    mean = lambda key: float(np.mean([r[key] for r in success])) if success else None
    info = json.loads(str(scene['info']))
    summary = dict(mode='outdoor', scene=info, count=len(rows), qualified_count=len(qualified),
                   requested_count=int(pairs['requested_count']), qualified_straight_blocked=sum(r['straight_blocked'] for r in qualified),
                   requested_blocked=int(pairs['requested_blocked']), steps=steps, duration_s=(steps - 1) * DT, seed=seed,
                   counts=counts, control_counts={k: sum(r['result'] == k for r in controls) for k in OUTCOMES},
                   success_rate=len(success) / len(qualified) if qualified else None,
                   success_avg_speed_mps=mean('avg_speed_mps'), success_path_over_shortest=mean('path_over_shortest'),
                   success_arrival_path_over_shortest=mean('arrival_path_over_shortest'),
                   observed_points=len(scene['points']), synthetic_ceiling_points=0, point_radius_m=renderer.radius,
                   depth=dict(shape=[renderer.height, renderer.width], near_m=renderer.near, far_m=renderer.far,
                              focal_px=renderer.f, cx_px=renderer.width / 2, cy_px=renderer.height / 2, missing=-1,
                              pose='right/down/forward columns in world; depth is camera Z'),
                   boundary='first sampled swept entry outside active XY columns or allowed relative-altitude interval',
                   collision='first swept observed-point clearance below randomized radius; near-margin half-step padding',
                   terminal_order='first sampled swept event, collision on equal sample, then radius arrival, then timeout',
                   sweep_sample_spacing_m=SWEEP_SPACING, reach_radius_m=REACH_RADIUS,
                   checkpoint_sha256=agent.checkpoint_digest, diffdrone_source_sha256=agent.source_digests,
                   wall_seconds=time.monotonic() - begin, rows=rows)
    lengths = np.asarray([len(rec['p']) for rec in episodes], np.int64)
    valid = np.arange(steps)[None, :] < lengths[:, None]
    arrays = {key: np.stack([rec[key][np.minimum(np.arange(steps), len(rec[key]) - 1)] for rec in episodes])
              for key in episodes[0]} if episodes else {}
    arrays.update(starts=starts, goals=goals, margins=np.asarray([r['margin_m'] for r in rows]),
                  results=np.asarray([r['result'] for r in rows], dtype='U13'), pair_kind=kinds, dt=np.float64(DT),
                  frame_count=lengths, valid=valid)
    return summary, arrays
