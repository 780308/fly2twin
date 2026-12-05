"""Public-API mapper replay for the frozen single-sensor Truck scene."""

from copy import copy

import numpy as np
import pycolmap as pc
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized, spsolve
from scipy.spatial.transform import Rotation

from trace import make_graph


def shrink(values):
    return np.sign(values) * np.maximum(np.abs(values) - 1, 0)


def solve_lad(matrix, solve_normal, residual, iterations):
    """Coordinatewise LAD linear step with the COLMAP ADMM thresholds."""
    z, dual = np.zeros_like(residual), np.zeros_like(residual)
    transpose = matrix.T
    for _ in range(iterations):
        step = solve_normal(transpose @ (residual + z - dual))
        projected = matrix @ step
        previous = z
        z = shrink(projected - residual + dual)
        primal = projected - z - residual
        dual += primal
        eps_primal = 1e-4 * np.sqrt(3 * matrix.shape[0]) + 1e-2 * max(
            np.linalg.norm(residual), np.linalg.norm(projected), np.linalg.norm(z))
        eps_dual = 1e-4 * np.sqrt(3 * matrix.shape[1]) + 1e-2 * np.linalg.norm(transpose @ dual)
        if np.linalg.norm(primal) < eps_primal and np.linalg.norm(transpose @ (z - previous)) < eps_dual:
            break
    return step


def solve_so3(initial, first, second, observed, weights, options):
    """Right increments, row-scaled LAD, then Geman–McClure IRLS."""
    weights = np.asarray(weights, dtype=np.float64)
    nimages, npairs = len(initial), len(first)
    # The gauge anchors the first image's initialized world-to-camera rotation.
    # Store the three coordinate systems as separate columns of one matrix.
    idx = np.r_[np.arange(npairs), np.arange(npairs), npairs]
    incidence = sparse.csr_matrix((np.r_[-np.ones(npairs), np.ones(npairs), 1],
                                   (idx, np.r_[first, second, 0])), shape=(npairs + 1, nimages))
    confidence = np.r_[weights, 1]
    design = incidence.multiply(confidence[:, None]).tocsc()
    ridge = sparse.eye(nimages, format="csc") * options.ridge_regularization
    solve_normal = factorized((design.T @ design + ridge).tocsc())
    rotation = initial
    anchor = initial[0]
    history = []

    def residual_vector(estimate):
        relative = estimate[second].inv() * observed * estimate[first]
        return np.vstack([-relative.as_rotvec(), (anchor.inv() * estimate[0]).as_rotvec()])

    def median_residual(vector):
        return float(np.rad2deg(np.median(np.linalg.norm(vector[:-1], axis=1))))

    initial_residual = residual_vector(rotation)
    prev_norm = 0.
    for j in range(options.max_num_l1_iterations):
        residual = residual_vector(rotation)
        step = solve_lad(design, solve_normal, residual * confidence[:, None], min(10 * 2**j, 100))
        norm = np.linalg.norm(step)
        rotation = rotation * Rotation.from_rotvec(-step)
        avg = float(np.linalg.norm(step, axis=1).mean())
        history.append({"stage": "L1", "iteration": j + 1, "mean_step_rad": avg,
                        "median_pair_residual_deg": median_residual(residual),
                        "weighted_l1_cost": float(np.sum(np.abs(residual[:-1]) * weights[:, None]))})
        if avg < options.l1_step_convergence_threshold or abs(prev_norm - norm) < 1e-12:
            break
        prev_norm = norm
    sigma = np.deg2rad(options.irls_loss_parameter_sigma)
    for j in range(options.max_num_irls_iterations):
        residual = residual_vector(rotation)
        robust = np.r_[sigma**2 / (np.square(residual[:-1]).sum(axis=1) + sigma**2)**2, 1]
        weighted_transpose = incidence.T.multiply(robust * confidence)
        step = spsolve((weighted_transpose @ incidence + ridge).tocsc(), weighted_transpose @ residual)
        if not np.isfinite(step).all():
            raise ValueError("IRLS returned a non-finite step")
        rotation = rotation * Rotation.from_rotvec(-step)
        avg = float(np.linalg.norm(step, axis=1).mean())
        history.append({"stage": "IRLS", "iteration": j + 1, "mean_step_rad": avg,
                        "median_pair_residual_deg": median_residual(residual)})
        if avg < options.irls_step_convergence_threshold:
            break
    residual_deg = np.rad2deg(np.linalg.norm(residual_vector(rotation)[:-1], axis=1))
    return rotation, residual_deg, {"initial_median_pair_residual_deg": median_residual(initial_residual),
                                    "weights_min": float(weights.min()), "weights_max": float(weights.max()),
                                    "weights_nonunit": int(np.count_nonzero(weights != 1)), "trace": history}


def rotations_once(graph, pair_data, model, pose_priors, options, weights, only_registered):
    """Use the wheel's native maximum spanning tree with its original counts."""
    initialization = copy(options)
    initialization.max_num_l1_iterations = 0
    initialization.max_num_irls_iterations = 0
    initialization.max_rotation_error_deg = 0
    initialization.filter_unregistered = only_registered
    if not pc.run_rotation_averaging(initialization, graph, model, pose_priors):
        raise RuntimeError("native maximum spanning tree initialization failed")
    images = sorted(model.reg_image_ids())
    index = {image_id: row for row, image_id in enumerate(images)}
    active = [identifier for identifier in sorted(pair_data) if graph.is_valid(identifier)]
    endpoints = np.array([pc.pair_id_to_image_pair(identifier) for identifier in active])
    first, second = np.array([[index[a], index[b]] for a, b in endpoints]).T
    for identifier, (a, b) in zip(active, endpoints):
        if graph.get_edge(int(a), int(b)).num_matches != pair_data[identifier]["cached_inliers"]:
            raise ValueError("native graph count was modified")
    initial = Rotation.from_quat([model.image(image).cam_from_world().rotation.quat for image in images])
    observed = Rotation.from_quat([pair_data[identifier]["pair_cam2_from_cam1"]["quat_xyzw"] for identifier in active])
    solved, error, audit = solve_so3(initial, first, second, observed, [weights[i] for i in active], options)
    for image_id, quaternion in zip(images, solved.as_quat()):
        image = model.image(image_id)
        image.frame.set_cam_from_world(image.camera_id, pc.Rigid3d(pc.Rotation3d(quaternion), np.full(3, np.nan)))
    good = error <= options.max_rotation_error_deg
    for identifier, keep in zip(active, good):
        if not keep:
            graph.set_invalid_edge(identifier)
    kept = endpoints[good]
    kept_indices = np.array([[index[a], index[b]] for a, b in kept], dtype=np.int64).reshape(-1, 2)
    adj = sparse.coo_matrix((np.ones(len(kept)), kept_indices.T), shape=(len(images), len(images))).tocsr()
    ncomponents, labels = connected_components(adj, directed=False)
    population = np.bincount(labels, minlength=ncomponents)
    largest = int(np.argmax(population))
    component = {image for image, label in zip(images, labels) if int(label) == largest}
    for image in set(images) - component:
        model.deregister_frame(model.image(image).frame_id)
    graph.invalidate_pairs_outside_active_image_ids(component)
    return {**audit, "candidate_edges": len(active), "valid_after_rotation_filter": int(good.sum()),
            "components_after_filtering": population.tolist(), "largest_component": len(component),
            "pairs": [{"pair_id": identifier, "residual_deg": float(residual), "valid": graph.is_valid(identifier),
                       "cycle_weight": weights[identifier]} for identifier, residual in zip(active, error)]}


def replay_rotations(cache, mapper, weights):
    options = mapper.get_rotation_averaging()
    if options.use_gravity or options.weight_type != pc.RotationWeightType.GEMAN_MCCLURE:
        raise ValueError("weighted replay is restricted to the frozen non-gravity Geman–McClure settings")
    if cache.num_cameras() != 1 or cache.num_frames() != cache.num_images():
        raise ValueError("weighted replay needs a one-camera, singleton-frame scene")
    scratch = pc.Reconstruction()
    scratch.load(cache)
    graph, pairs = make_graph(cache)
    stages = {"component_prepass": rotations_once(graph, pairs, scratch, cache.pose_priors, options, weights, False)}
    name_subset = {scratch.image(i).name for i in scratch.reg_image_ids()}
    cache = pc.DatabaseCache.create_from_cache(cache, pc.DatabaseCacheOptions(image_names=name_subset))
    model = pc.Reconstruction()
    model.load(cache)
    graph, pairs = make_graph(cache)
    for i, only_registered in enumerate((False, True), 1):
        stages[f"rotation_pass_{i}"] = rotations_once(
            graph, pairs, model, cache.pose_priors, options, weights, only_registered)
    return model, cache, graph, pairs, stages


def establish_tracks(model, cache, pair_ids, options):
    """Reconstruct the native union/find membership on unchanged retained pairs."""
    if options.track_required_tracks_per_view < 2**31 - 1 or options.keep_max_num_tracks < 2**31 - 1:
        raise ValueError("weighted replay requires the frozen unlimited track-selection settings")
    images = sorted(model.reg_image_ids())
    offsets = np.r_[0, np.cumsum([model.image(i).num_points2D() for i in images])]
    offset = dict(zip(images, offsets[:-1]))
    correspondence = cache.correspondence_graph
    observations = []
    for identifier in pair_ids:
        a, b = pc.pair_id_to_image_pair(identifier)
        matches = correspondence.extract_matches_between_images(a, b)
        observations.append(matches.astype(np.int64) + [offset[a], offset[b]])
    observations = np.concatenate(observations)
    nodes, inverse = np.unique(observations, return_inverse=True)
    row, col = inverse.reshape(-1, 2).T
    adj = sparse.coo_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(len(nodes), len(nodes))).tocsr()
    total_tracks, labels = connected_components(adj, directed=False)
    order = np.argsort(labels, kind="stable")
    nodes = nodes[order]
    image_rows = np.searchsorted(offsets[1:], nodes, side="right")
    keypoints = nodes - offsets[image_rows]
    groups = np.r_[0, np.cumsum(np.bincount(labels, minlength=total_tracks))]
    xy = [np.array([p.xy for p in model.image(i).points2D]) for i in images]
    discarded_inconsistent = 0
    threshold_squared = options.track_intra_image_consistency_threshold**2
    candidates = []
    for left, right in zip(groups[:-1], groups[1:]):
        if right - left < options.track_min_num_views_per_track:
            continue
        image_rows_group, keys_group = image_rows[left:right], keypoints[left:right]
        distinct, starts, counts = np.unique(image_rows_group, return_index=True, return_counts=True)
        if len(distinct) < options.track_min_num_views_per_track:
            continue
        consistent = True
        for image_row, start, count in zip(distinct, starts, counts):
            if count > 1:
                pixels = xy[image_row][keys_group[start:start + count]]
                if np.square(pixels[:, None] - pixels).sum(axis=2).max() > threshold_squared:
                    consistent = False
                    break
        if consistent:
            candidates.append((left, right))
        else:
            discarded_inconsistent += 1
    for identifier, (left, right) in enumerate(sorted(candidates, key=lambda span: (-(span[1] - span[0]), span[0])), 1):
        elements = [pc.TrackElement(images[im], int(key)) for im, key in zip(image_rows[left:right], keypoints[left:right])]
        model.add_point3D_with_id(identifier, pc.Point3D(xyz=np.zeros(3), track=pc.Track(elements)))
    return {"valid_edges_used": len(pair_ids), "union_tracks": total_tracks,
            "union_observations": len(nodes), "discarded_inconsistent": discarded_inconsistent,
            "selected_tracks": model.num_points3D(), "selected_observations": model.compute_num_observations()}


def native_position(model, graph, mapper):
    if not pc.run_global_positioning(mapper.get_global_positioning(), graph, model):
        raise RuntimeError("native global positioning failed")
    observation = pc.ObservationManager(model)
    angular = pc.ReprojectionErrorType.ANGULAR
    # All images share one calibration, so the two native passes collapse
    # to one threshold depending on the prior focal flag.
    camera, = model.cameras.values()
    factor = 1 if camera.has_prior_focal_length else 2
    observation.filter_points3D_with_large_reprojection_error(
        factor * mapper.max_angular_reproj_error_deg, model.point3D_ids(), angular)
    observation.filter_points3D_with_small_triangulation_angle(mapper.min_tri_angle_deg, model.point3D_ids())
    observation.filter_points3D_with_large_reprojection_error(
        10 * mapper.max_normalized_reproj_error, model.point3D_ids(), pc.ReprojectionErrorType.NORMALIZED)
    model.normalize()


def native_ba(model, options, fixed_rotation):
    options = copy(options)
    options.constant_rig_from_world_rotation = fixed_rotation
    config = pc.BundleAdjustmentConfig()
    for image_id in model.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    adjuster = pc.create_default_bundle_adjuster(options, config, model)
    summary = adjuster.solve()
    if not summary.is_solution_usable():
        raise RuntimeError(f"native Ceres BA failed: {summary.brief_report()}")
    return summary.brief_report()


def normalized_filter(model, mapper, scaling=1):
    return pc.ObservationManager(model).filter_points3D_with_large_reprojection_error(
        scaling * mapper.max_normalized_reproj_error, model.point3D_ids(), pc.ReprojectionErrorType.NORMALIZED)


def final_filter(model, mapper):
    normalized_filter(model, mapper)
    pc.ObservationManager(model).filter_points3D_with_small_triangulation_angle(
        mapper.min_tri_angle_deg, model.point3D_ids())


def statistics(model):
    return {"images": model.num_reg_images(), "points": model.num_points3D(),
            "observations": model.compute_num_observations()}


def run_weighted(cache, options, weights, images, out, write):
    mapper = options.mapper
    model, cache, graph, pairs, rotation_audit = replay_rotations(cache, mapper, weights)
    write(out / "weighted_rotation.json", rotation_audit)
    qualified = [identifier for identifier in sorted(pairs) if graph.is_valid(identifier)]
    track_audit = establish_tracks(model, cache, qualified, mapper)
    write(out / "weighted_tracks.json", track_audit)
    stage_statistics = {"tracks": track_audit}

    def snapshot(tag):
        model.update_point_3d_errors()
        target = out / tag
        target.mkdir()
        model.write_binary(target)
        stage_statistics[tag] = statistics(model)
        write(out / "weighted_stages.json", stage_statistics)

    print("weighted Track establishment:", track_audit, flush=True)
    native_position(model, graph, mapper)
    snapshot("positioned")
    ba_options = mapper.get_bundle_adjustment()
    stage_statistics["ba"] = []
    j = 0
    while j < mapper.ba_num_iterations:
        for fixed in (True, False):
            if (fixed and mapper.ba_skip_fixed_rotation_stage) or (not fixed and mapper.ba_skip_joint_optimization_stage):
                continue
            stage_statistics["ba"].append(native_ba(model, ba_options, fixed))
        model.normalize()
        snapshot(f"ba_{j}")
        deleted = 0
        while j < mapper.ba_num_iterations:
            deleted += normalized_filter(model, mapper, max(3 - j, 1))
            if deleted > 1e-3 * model.num_points3D():
                break
            j += 1
        j += 1
    final_filter(model, mapper)

    model.delete_all_points2D_and_points3D()
    incremental = pc.IncrementalMapper(cache)
    incremental.begin_reconstruction(model)
    tri = mapper.get_retriangulation()
    for image_id in model.reg_image_ids():
        incremental.triangulate_image(tri, image_id)
    refine_options = copy(ba_options)
    refine_options.print_summary = False
    refine_options.ceres.solver_options.max_num_iterations = 50
    refine_options.ceres.solver_options.max_linear_solver_iterations = 100
    incremental.iterative_global_refinement(5, .0005, pc.IncrementalMapperOptions(random_seed=tri.random_seed),
                                            refine_options, tri, True)
    incremental.end_reconstruction(False)
    normalized_filter(model, mapper)
    stage_statistics["final_ba"] = native_ba(model, ba_options, False)
    model.normalize()
    final_filter(model, mapper)
    model.extract_colors_for_all_images(images, options.num_threads)
    snapshot("export")
    return out / "export"
