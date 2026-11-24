"""Leave-one-frame-out evaluation of two weighted CART regression trees."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from B002_depth_snap import DT as PLY_VERTEX
from C002_cnn_confidence import FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv
from D001_anchor_direction_oracle import ACTIONS, BASE, MOVE_THRESHOLD_M, outcome

D001 = ROOT / "results/D001-anchor-direction-oracle-001"
C001 = ROOT / "results/C001-confidence-error-001"
PLAN = ROOT / "docs/D001_anchor_direction_learning_plan.md"
MAX_DEPTH = 4
MIN_LEAF = 64
SEED = 17
FEATURES = (
    "center_confidence_percentile", "range_3x3_relative", "range_5x5_relative",
    "anchor_rgb_distance", "anchor_path_cost", "anchor_image_distance_px",
    "anchor_depth_change_relative", "anchor_confidence_percentile",
    "opposite_available", "opposite_rgb_distance", "opposite_path_cost",
    "opposite_image_distance_px", "opposite_depth_change_relative",
    "opposite_confidence_percentile", "path_cost_minus_opposite",
    "absolute_anchor_depth_gap_relative",
)


def build_features(arrays, rgb, raw, confidence):
    pixels = arrays["target_flat"]
    anchors = arrays["anchor_flat"]
    available = arrays["available"][:, 1:]
    safe_anchor = np.where(available, anchors, pixels[:, None])
    z = arrays["candidate_depth_m"]
    center = z[:, 0]
    h, w = raw.shape
    y, x = np.divmod(pixels, w)
    ay, ax = np.divmod(safe_anchor, w)
    rank = np.searchsorted(np.sort(confidence.ravel()), confidence.ravel(), side="right") / raw.size
    rgb_flat = rgb.reshape(-1, 3).astype(np.float64)
    rgb_distance = np.linalg.norm(rgb_flat[pixels][:, None] - rgb_flat[safe_anchor], axis=-1)
    rgb_distance /= 255 * np.sqrt(3)
    path_cost = np.where(available, arrays["path_cost"], 0)
    relative_move = np.where(available, (z[:, 1:] - center[:, None]) / center[:, None], 0)
    xy_distance = np.hypot(ay - y[:, None], ax - x[:, None])
    anchor_rank = np.where(available, rank[safe_anchor], 0)
    local_ranges = []
    for size in (3, 5):
        kernel = np.ones((size, size), np.uint8)
        hi = cv2.dilate(raw, kernel, borderType=cv2.BORDER_REPLICATE)
        lo = cv2.erode(raw, kernel, borderType=cv2.BORDER_REPLICATE)
        local_ranges.append((hi[y, x] - lo[y, x]) / center)
    depth_gap = np.where(available.all(1), np.abs(z[:, 2] - z[:, 1]) / center, 0)
    features = []
    for j in range(2):
        other = 1 - j
        features.append(np.column_stack((
            rank[pixels], *local_ranges, rgb_distance[:, j], path_cost[:, j], xy_distance[:, j],
            relative_move[:, j], anchor_rank[:, j], available[:, other], rgb_distance[:, other],
            path_cost[:, other], xy_distance[:, other], relative_move[:, other], anchor_rank[:, other],
            np.where(available[:, other], path_cost[:, j] - path_cost[:, other], 0), depth_gap,
        )))
    assert np.isfinite(features).all() and len(FEATURES) == features[0].shape[1]
    return features


def fit_tree(x, y, weights):
    """Greedily minimize weighted squared error over all valid CART splits."""
    random = np.random.default_rng(SEED)

    def build(index, depth):
        label, weight = y[index], weights[index]
        total_w = weight.sum()
        total_y = np.dot(weight, label)
        node = dict(prediction_cm=float(total_y / total_w), samples=len(index),
                    sample_weight=float(total_w))
        if depth >= MAX_DEPTH or len(index) < 2 * MIN_LEAF:
            return node
        best_score = total_y ** 2 / total_w  # The constant sum(w * label**2) cancels.
        best_split = None
        for feature in random.permutation(x.shape[1]):
            values = x[index, feature]
            order = np.argsort(values, kind="stable")
            sv = values[order]
            positions = np.flatnonzero(sv[:-1] < sv[1:])
            positions = positions[(positions >= MIN_LEAF - 1) &
                                  (positions + 1 <= len(index) - MIN_LEAF)]
            if not positions.size:
                continue
            prefix_w = np.cumsum(weight[order])[positions]
            prefix_y = np.cumsum((weight * label)[order])[positions]
            score = prefix_y ** 2 / prefix_w + (total_y - prefix_y) ** 2 / (total_w - prefix_w)
            pick = score.argmax()
            if score[pick] > best_score + 1e-10:
                best_score = score[pick]
                cut = positions[pick]
                best_split = int(feature), float((sv[cut] + sv[cut + 1]) / 2)
        if best_split is not None:
            feature, threshold = best_split
            left = x[index, feature] <= threshold
            node.update(feature=FEATURES[feature], feature_index=feature, threshold=threshold,
                        left=build(index[left], depth + 1), right=build(index[~left], depth + 1))
        return node

    assert len(y) and np.isfinite(y).all()
    return build(np.arange(len(y)), 0)


def predict(tree, features):
    result = np.empty(len(features), dtype=np.float64)

    def visit(node, index):
        if "feature_index" not in node:
            result[index] = node["prediction_cm"]
            return
        left = features[index, node["feature_index"]] <= node["threshold"]
        visit(node["left"], index[left])
        visit(node["right"], index[~left])

    visit(tree, np.arange(len(result)))
    return result


def direction_figure(path, rgb, pixels, action):
    colors = np.array([[255, 220, 0], [55, 139, 255], [255, 68, 51]], dtype=np.uint8)
    panel = rgb.copy()
    panel.reshape(-1, 3)[pixels] = colors[action]
    h, w = rgb.shape[:2]
    canvas = Image.new("RGB", (2 * w, h + 24), "white")
    canvas.paste(Image.fromarray(rgb), (0, 24))
    canvas.paste(Image.fromarray(panel), (w, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), "Original RGB", fill="black")
    draw.text((w + 5, 5), "D002 tree | blue: near, red: far, yellow: keep", fill="black")
    canvas.save(path)


def read_points(path):
    with path.open("rb") as stream:
        while (line := stream.readline()) != b"end_header\n":
            if not line:
                raise ValueError(f"Missing PLY header in {path}")
        return np.fromfile(stream, dtype=PLY_VERTEX)


def load_inputs(d001):
    if SOURCE.is_file():
        assert sha(SOURCE) == d001["source_sha256"]
        with np.load(SOURCE) as vg:
            arrays = tuple(vg[key][1:] for key in (
                "rgb", "intrinsics", "extrinsics", "depth", "confidence"
            ))
        return arrays, {"prediction_npz_sha256": sha(SOURCE)}

    metadata = C001 / "manifest.json"
    evaluation = C001 / "evaluation_arrays.npz"
    original = json.loads(metadata.read_text())
    assert original["prediction_sha256"] == d001["source_sha256"]
    assert original["gt_scale"] == d001["scale"]
    with np.load(evaluation) as data:
        assert tuple(data["frames"][1:]) == FRAMES
        intrinsics, extrinsics, depth_m, confidence = tuple(data[key][1:] for key in (
            "intrinsics", "extrinsics", "camera_z_pred_m", "confidence"
        ))
    source_hashes = {"c001_evaluation_sha256": sha(evaluation), "c001_manifest_sha256": sha(metadata)}
    rgb = []
    channels = ("red", "green", "blue")
    for i, frame in enumerate(FRAMES):
        original_ply = BASE / f"frame_{frame:02d}/pass_00.ply"
        pts = read_points(original_ply)
        d001_pts = read_points(D001 / f"frame_{frame:02d}/keep.ply")
        assert len(pts) == len(d001_pts) == depth_m[i].size
        assert all(np.array_equal(pts[c], d001_pts[c]) for c in channels)
        y, x = np.indices(depth_m[i].shape)
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(intrinsics[i]).T
        camera = rays * (depth_m[i] / d001["scale"])[..., None]
        world = (camera - extrinsics[i, :, 3]) @ np.linalg.inv(extrinsics[i, :, :3]).T
        assert all(np.array_equal(pts[c], world[..., j].astype(np.float32).ravel())
                   for j, c in enumerate("xyz"))
        rgb.append(np.stack([pts[c] for c in channels], axis=-1).reshape(*depth_m[i].shape, 3))
        source_hashes[f"frame_{frame:02d}_rgb_ply_sha256"] = sha(original_ply)
    # Relative neighborhood ranges are invariant to the common positive scale.
    return (np.stack(rgb), intrinsics, extrinsics, depth_m, confidence), source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D002-anchor-direction-tree-001")
    out = parser.parse_args().out
    metadata = D001 / "manifest.json"
    d001 = json.loads(metadata.read_text())
    scale = d001["scale"]
    (rgbs, intrinsics, extrinsics, raw, confidence), input_source = load_inputs(d001)
    inputs = {}
    for i, frame in enumerate(FRAMES):
        candidate_path = D001 / f"frame_{frame:02d}/candidates.npz"
        with np.load(candidate_path) as data:
            arrays = {key: data[key] for key in ("target_flat", "anchor_flat", "available", "candidate_depth_m",
                                                "path_cost", "gt_valid", "error_m", "oracle_action", "evaluated_orphan")}
            assert np.array_equal(confidence[i], data["confidence"])
        inputs[frame] = dict(arrays=arrays, candidate_sha256=sha(candidate_path),
                             features=build_features(arrays, rgbs[i], raw[i], confidence[i]))
    out.mkdir(parents=True, exist_ok=False)
    rows, records = [], []
    for i, frame in enumerate(FRAMES):
        train_frames = [f for f in FRAMES if f != frame]
        data = inputs[frame]
        arrays = data["arrays"]
        available = arrays["available"]
        scores = np.full(available.shape, -np.inf)
        scores[:, 0] = 0
        trees = {}
        training_counts = {}
        for j, name in enumerate(ACTIONS[1:]):
            features, labels, weights = [], [], []
            training_counts[name] = {}
            for train_frame in train_frames:
                train = inputs[train_frame]
                train_arrays = train["arrays"]
                keep = train_arrays["gt_valid"] & train_arrays["available"][:, j + 1]
                count = int(keep.sum())
                training_counts[name][str(train_frame)] = count
                if count:
                    error = train_arrays["error_m"][keep]
                    labels.append((error[:, 0] - error[:, j + 1]) * 100)
                    weights.append(np.full(count, 1.0 / count))
                    features.append(train["features"][j][keep])
            tree = fit_tree(np.concatenate(features), np.concatenate(labels), np.concatenate(weights))
            trees[name] = tree
            feasible = available[:, j + 1]
            scores[feasible, j + 1] = predict(tree, data["features"][j][feasible])
        action = scores.argmax(axis=1)  # Keep ties at zero, then near before far.
        target = arrays["target_flat"]
        assert available[np.arange(len(target)), action].all()
        with np.load(BASE / f"frame_{frame:02d}/depths.npz") as d:
            baseline = d["passes_depth_m"][-1]
            gt, valid, edge = (d[key] for key in ("gt_m", "valid", "gt_boundary"))
        orphan = arrays["evaluated_orphan"]
        depth = outcome(baseline, target, action, arrays["candidate_depth_m"])
        assert np.array_equal(depth[~orphan], baseline[~orphan])
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        (folder / "trees.json").write_text(json.dumps(dict(train_frames=train_frames, holdout=frame,
            features=FEATURES, training_counts=training_counts, trees=trees), indent=2) + "\n")
        before = np.abs(baseline - gt)
        after = np.abs(depth - gt)
        moved = np.abs(depth - baseline) >= MOVE_THRESHOLD_M
        evaluated_moves = moved & valid
        areas = dict(all=valid, boundary=edge, orphan=orphan, orphan_boundary=orphan & edge,
                     changed=moved, outside_orphan=~orphan)
        evaluate(rows, frame, SEED, "tree", depth, baseline, gt, valid, areas)
        np.savez_compressed(folder / "predictions.npz", target_flat=target, action=action,
                            predicted_improvement_cm=scores, candidate_depth_m=arrays["candidate_depth_m"],
                            available=available, near_features=data["features"][0], far_features=data["features"][1],
                            depth_m=depth, before_abs_error_m=before, after_abs_error_m=after,
                            moved_at_least_1mm=moved, valid=valid, gt_boundary=edge, orphan=orphan)
        export_ply(folder, "tree", depth, rgbs[i], intrinsics[i], extrinsics[i], scale, orphan, moved)
        direction_figure(folder / "directions.png", rgbs[i], target, action)
        counts = np.bincount(action, minlength=3)
        delta = (after - before)[evaluated_moves]
        record = dict(frame=frame, train_frames=train_frames, keep=int(counts[0]), near=int(counts[1]),
                      far=int(counts[2]), moved_at_least_1mm=int(moved.sum()),
                      exact_oracle_action=int((action == arrays["oracle_action"]).sum()),
                      moved_improved=int((delta < -1e-6).sum()), moved_worsened=int((delta > 1e-6).sum()),
                      moved_equal=int((np.abs(delta) <= 1e-6).sum()))
        records.append(record)
        print(record, flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "decisions_frames.csv", records)
    summary = {
        area: float(np.mean([r["mae_cm"] for r in rows if r["area"] == area and r["mae_cm"] is not None]))
        for area in ("all", "boundary", "orphan", "orphan_boundary", "outside_orphan")
    }
    (out / "manifest.json").write_text(json.dumps(dict(code="D002", status="completed", model="weighted CART",
        max_depth=MAX_DEPTH, min_leaf=MIN_LEAF, seed=SEED, depth_scale=scale, scene=d001["scene"],
        features=FEATURES, folds=records, equal_frame_mean_mae_cm=summary,
        baseline_d001_equal_frame_mean_mae_cm=d001["equal_frame_mean_mae_cm"],
        candidate_sha256={str(f): inputs[f]["candidate_sha256"] for f in FRAMES},
        plan_sha256=sha(PLAN), d001_manifest_sha256=sha(metadata), source_inputs=input_source,
        original_prediction_sha256=d001["source_sha256"],
        script_sha256=sha(Path(__file__))), indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
