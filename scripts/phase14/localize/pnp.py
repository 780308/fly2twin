"""PnP worker. Reads query pixels/intrinsics and candidate RGB-D/poses from stdin."""

import json
import sys

import cv2
import numpy as np

CONFIG = {
    "feature": "OpenCV SIFT", "max_features": 2048, "candidate_limit": 5,
    "matching": "mutual BF-L2 two-neighbor ratio", "ratio_strictly_below": 0.75,
    "depth_sampling": "nearest integer pixel, finite and positive optical-axis metres",
    "pnp": "EPNP-RANSAC followed by LM on initial consensus",
    "iterations": 1000, "reprojection_px": 3.0, "confidence": 0.999,
    "min_inliers": 12, "min_inlier_fraction": 0.25, "opencv_seed": 13,
    "candidate_selection": "most final inliers, lowest final inlier median px, first coarse rank",
}


def features(detector, image):
    keypoints, descriptors = detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
    return np.asarray([point.pt for point in keypoints]).reshape((-1, 2)), descriptors


def match(query, candidate):
    if query is None or candidate is None or min(len(query), len(candidate)) < 2:
        return np.empty((0, 2), dtype=int)

    def lowe(neighbors):
        return {a.queryIdx: a.trainIdx for a, b in neighbors
                if a.distance < CONFIG["ratio_strictly_below"] * b.distance}

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = lowe(matcher.knnMatch(query, candidate, k=2))
    reverse = lowe(matcher.knnMatch(candidate, query, k=2))
    return np.asarray([(q, g) for q, g in forward.items() if reverse.get(g) == q],
                      dtype=int).reshape((-1, 2))


def lift(uv, z, K, c2w):
    pixels = np.floor(uv + 0.5).astype(int)
    inside = ((pixels >= 0) & (pixels < np.array(z.shape[::-1]))).all(axis=1)
    index = np.flatnonzero(inside)
    x, y = pixels[inside].T
    depth = z[y, x]
    good = np.isfinite(depth) & (depth > 0)
    index = index[good]
    rays = np.column_stack((uv[index], np.ones(len(index)))) @ np.linalg.inv(K).T
    xyz = rays * depth[good, None]
    return index, xyz @ c2w[:3, :3].T + c2w[:3, 3]


def enough(n, total):
    return n >= CONFIG["min_inliers"] and n >= CONFIG["min_inlier_fraction"] * total


def estimate(object_points, observed, K):
    # OpenCV uses positive focal lengths. Undo the corresponding image reflections
    # about the principal point so its 3 px threshold stays in native pixel units.
    K_cv = K.copy()
    K_cv[[0, 1], [0, 1]] = np.abs(K_cv[[0, 1], [0, 1]])
    image = (observed - K[:2, 2]) * np.sign([K[0, 0], K[1, 1]]) + K[:2, 2]
    cv2.setRNGSeed(CONFIG["opencv_seed"])
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points, image, K_cv, None, flags=cv2.SOLVEPNP_EPNP,
            iterationsCount=CONFIG["iterations"], reprojectionError=CONFIG["reprojection_px"],
            confidence=CONFIG["confidence"],
        )
        if not ok or inliers is None:
            return {"status": "RANSAC_FAILED"}
        consensus = inliers.ravel()
        if not enough(len(consensus), len(image)):
            return {"status": "INSUFFICIENT_RANSAC_INLIERS", "ransac_inliers": len(consensus)}
        rvec, tvec = cv2.solvePnPRefineLM(object_points[consensus], image[consensus], K_cv, None, rvec, tvec)
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, K_cv, None)
        rotation, _ = cv2.Rodrigues(rvec)
    except cv2.error:
        return {"status": "OPENCV_SOLVER_ERROR"}
    if not all(np.isfinite(array).all() for array in (projected, rotation, tvec)):
        return {"status": "NONFINITE_POSE"}

    error = np.linalg.norm(projected.reshape(-1, 2) - image, axis=1)
    positive = (object_points @ rotation[2] + tvec[2, 0]) > 0
    final = error[positive & (error <= CONFIG["reprojection_px"])]
    checks = {"ransac_inliers": len(consensus), "inliers": len(final),
              "inlier_fraction": len(final) / len(image)}
    if not enough(len(final), len(image)):
        return {"status": "INSUFFICIENT_REFINED_INLIERS", **checks}
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = (-rotation.T @ tvec).ravel()
    return {"status": "SOLVED", "median_px": float(np.median(final)),
            "estimate_c2w": c2w.tolist(), **checks}


def attempt(qfeatures, gfeatures, depth, candidate_pose, Kq, Kg):
    q_uv, q_descriptors = qfeatures
    g_uv, g_descriptors = gfeatures
    pairs = match(q_descriptors, g_descriptors)
    if len(pairs) < CONFIG["min_inliers"]:
        return {"status": "INSUFFICIENT_MATCHES", "mutual_matches": len(pairs)}
    index, points = lift(g_uv[pairs[:, 1]], depth, Kg, candidate_pose)
    counters = {"mutual_matches": len(pairs), "depth_matches": len(index)}
    if len(index) < CONFIG["min_inliers"]:
        return {"status": "INSUFFICIENT_DEPTH_MATCHES", **counters}
    result = estimate(points, q_uv[pairs[index, 0]], Kq)
    return {**result, **counters}


def infer(query, gallery, depths, poses, Kq, Kg, candidates, depth_statuses):
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    detector = cv2.SIFT_create(CONFIG["max_features"])
    g_features = [features(detector, pixels) if status == 0 else None
                  for pixels, status in zip(gallery, depth_statuses, strict=True)]
    rows = []
    for q_rgb, q_candidates in zip(query, candidates, strict=True):
        q_features = features(detector, q_rgb)
        attempts = []
        for rank, slot in enumerate(q_candidates, 1):
            g_features_at_slot = g_features[slot]
            if g_features_at_slot is None:
                result = {"status": ("VALID_DEPTH", "MISSING_DEPTH", "EMPTY_DEPTH", "INVALID_DEPTH")[
                    depth_statuses[slot]]}
            else:
                result = attempt(q_features, g_features_at_slot, depths[slot], poses[slot], Kq, Kg)
            attempts.append({"candidate_slot": int(slot), "coarse_rank": rank, **result})
        solved = [row for row in attempts if row["status"] == "SOLVED"]
        best = min(solved, key=lambda row: (-row["inliers"], row["median_px"], row["coarse_rank"]),
                   default=None)
        rows.append({"selected_rank": best["coarse_rank"] if best else None, "attempts": attempts})
    return rows


def main():
    arrays = [np.load(sys.stdin.buffer, allow_pickle=False) for _ in range(8)]
    if sys.stdin.buffer.read(1):
        raise ValueError("Unexpected PnP input")
    result = infer(*arrays)
    json.dump({"opencv": cv2.__version__, "rows": result}, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
