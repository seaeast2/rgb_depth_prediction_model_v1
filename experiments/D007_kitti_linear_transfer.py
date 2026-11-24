"""Transfer the D005 linear policy onto the earlier six-view KITTI clip."""
import argparse
import ctypes
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from C001_confidence_error import sha, write_csv
from C002_cnn_confidence import FRAMES, ROOT
from C002d_fixed_rgb_anchor import find_anchors
from C002e_propagate_anchors import propagation_graph
from D001_anchor_direction_oracle import BASE
from D002_anchor_direction_tree import build_features, D001
from D003_anchor_direction_svm import D002, input_features
from D006_joint_view_comparison import project, render, unproject, write_cloud

PROJECT = ROOT.parent / "vggt_sam_tag"
RUNS = PROJECT / "results/planar_residual_depth"
P25 = RUNS / "P25-kitti-edge-options-20261118-001"
P10 = RUNS / "three-sequences-P10input-20261118-001/outdoor/case.json"
ARCHIVE = PROJECT / "data/planar_residual_depth/P10/archives/kitti_drive0005.zip"
C002D_PASSES = 7
LINEAR_PASSES = 4
FRAC = 1 - 2 ** -LINEAR_PASSES
PASS_TOL_M = 0.001


def train_linear():
    rows, labels, weights = [], [], []
    for frame in FRAMES:
        with np.load(D001 / f"frame_{frame:02d}/candidates.npz") as a, np.load(
            D002 / f"frame_{frame:02d}/predictions.npz"
        ) as b:
            assert np.array_equal(a["target_flat"], b["target_flat"])
            assert np.array_equal(a["available"], b["available"])
            x, names = input_features(b["near_features"], b["far_features"], a["available"])
            valid = a["gt_valid"]
            rows.append(x[valid])
            labels.append(a["oracle_action"][valid])
            weights.append(np.full(valid.sum(), 1 / valid.sum()))
    x, y, w = np.concatenate(rows), np.concatenate(labels), np.concatenate(weights)
    w /= w.mean()
    scaler = StandardScaler().fit(x, sample_weight=w)
    model = SVC(kernel="linear", C=1.0, decision_function_shape="ovr", random_state=17)
    model.fit(scaler.transform(x), y, sample_weight=w)
    assert np.array_equal(model.classes_, [0, 1, 2])
    return scaler, model, names


def path_solver(library):
    engine = ctypes.CDLL(str(library.resolve()))
    integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    double = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    engine.direction_paths.argtypes = [ctypes.c_int, ctypes.c_int, integer, integer, double,
                                       double, double, double, integer, double, integer, double]
    engine.direction_paths.restype = None
    return engine.direction_paths


def candidates(rgb, raw, selected, target, anchors, eligible, solve):
    flat = raw.ravel()
    supported = np.zeros(flat.shape, bool)
    supported[target[anchors >= 0]] = True
    supported = supported.reshape(raw.shape)
    orphan = selected & ~supported
    blank = np.full(flat.shape, -1, dtype=np.int64)
    blank[target] = anchors
    unanchored, seeds, graph = propagation_graph(rgb, orphan, supported)
    test_nodes = np.flatnonzero(eligible.ravel()[unanchored]).astype(np.int32)
    test_pixels = unanchored[test_nodes]
    seed_anchors = blank[seeds]
    shape = graph.shape[0]
    n = len(unanchored)

    reverse = graph.T.tocsr()
    ngroups, labels = cv2.connectedComponents(orphan.astype(np.uint8), connectivity=8)
    groups = labels.ravel()[unanchored]
    node_z = np.concatenate((np.zeros(n), flat[seed_anchors])).astype(np.float64)
    lo = np.full(ngroups, np.inf)
    hi = np.full(ngroups, -np.inf)
    for node in range(n, shape):
        follower = graph.indices[graph.indptr[node]:graph.indptr[node+1]]
        np.minimum.at(lo, groups[follower], node_z[node])
        np.maximum.at(hi, groups[follower], node_z[node])
    center = flat[test_pixels].astype(np.float64)
    chosen = np.full((len(test_nodes), 2), -1, dtype=np.int32)
    costs = np.full(chosen.shape, np.inf, dtype=np.float64)
    solve(shape, len(test_nodes), reverse.indptr.astype(np.int32), reverse.indices.astype(np.int32),
          reverse.data.astype(np.float64), node_z, lo[groups[test_nodes]], hi[groups[test_nodes]],
          test_nodes, center, chosen.ravel(), costs.ravel())
    moving_available = chosen >= n
    anchor_ids = np.full(chosen.shape, -1, np.int64)
    anchor_ids[moving_available] = seed_anchors[chosen[moving_available] - n]
    goal = np.full(chosen.shape, np.nan, np.float32)
    goal[moving_available] = flat[anchor_ids[moving_available]]
    assert (goal[moving_available[:, 0], 0] < center[moving_available[:, 0]]).all()
    assert (goal[moving_available[:, 1], 1] > center[moving_available[:, 1]]).all()
    return dict(target_flat=test_pixels, anchor_flat=anchor_ids, path_cost=costs,
                available=np.column_stack((np.ones(len(center), bool), moving_available)),
                candidate_depth_m=np.column_stack((center, goal)).astype(np.float32)), orphan


def verify_paths(solve):
    with np.load(D001 / "frame_10/candidates.npz") as reference, np.load(
        BASE / "frame_10/depths.npz"
    ) as previous:
        from D002_anchor_direction_tree import read_points
        rgb_ply = read_points(BASE / "frame_10/pass_00.ply")
        raw = previous["passes_depth_m"][0]
        rgb = np.stack([rgb_ply[c] for c in ("red", "green", "blue")], axis=1).reshape(*raw.shape, 3)
        mask = np.zeros(raw.size, bool)
        mask[reference["target_flat"][::5]] = True
        reproduced, _ = candidates(rgb, raw, previous["selected"], previous["target_flat"],
                                   previous["anchor_flat"], mask.reshape(raw.shape), solve)
        assert np.array_equal(reproduced["available"], reference["available"][::5])
        assert np.allclose(reproduced["path_cost"], reference["path_cost"][::5], atol=1e-12, rtol=1e-12)
        matches = np.array_equal(reproduced["candidate_depth_m"], reference["candidate_depth_m"][::5],
                                 equal_nan=True)
        if not matches:
            same = np.isclose(reproduced["candidate_depth_m"], reference["candidate_depth_m"][::5],
                              atol=0, rtol=0, equal_nan=True).all(1)
            raise ValueError(f"Candidate mismatch in {(~same).sum()} of {len(same)} verified targets")
        return len(reproduced["target_flat"])


def sparse_reference(rgb, files, shape):
    with P10.open() as stream:
        case = json.load(stream)
    by_name = {Path(i["source"]).stem: i for i in case["images"]}
    t = np.array(case["metadata"]["T_camera2_velodyne"], np.float64)
    outputs, provenance = [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for img, record in zip(rgb, files):
            source = Path(record["source"])
            frame = by_name[source.stem]
            rgb_bytes = archive.read("/".join(source.parts[-5:]))
            assert hashlib.sha256(rgb_bytes).hexdigest() == record["sha256"]
            with Image.open(io.BytesIO(rgb_bytes)) as im:
                w, h = im.size
                crop_w, crop_h = min(w, 2*h), min(h, 2*w)
                x, y = (w-crop_w)//2, (h-crop_h)//2
                cropped = im.convert("RGB").crop((x, y, x+crop_w, y+crop_h))
                assert np.array_equal(np.array(cropped.resize(shape[::-1], Image.Resampling.BICUBIC)), img)
            k_original = np.linalg.solve(np.asarray(frame["A"]), np.asarray(frame["K"]))
            sx, sy = shape[1] / crop_w, shape[0] / crop_h
            affine = np.array([[sx, 0., (0.5-x)*sx-0.5], [0., sy, (0.5-y)*sy-0.5], [0., 0., 1.]])
            k = affine @ k_original
            scan_file = "/".join(Path(frame["GT_velodyne_path"]).parts[-5:])
            scan = archive.read(scan_file)
            xyz = np.frombuffer(scan, dtype="<f4").reshape(-1, 4)[:, :3]
            velo_z, pixel, valid = project(xyz, k, t[:3], shape)
            buffer = np.full(np.prod(shape), np.inf, dtype=np.float32)
            np.minimum.at(buffer, pixel[valid], velo_z[valid])
            buffer[np.isinf(buffer)] = np.nan
            outputs.append(buffer.reshape(shape))
            provenance.append(dict(frame=int(source.stem), scan=scan_file,
                                   sha256=hashlib.sha256(scan).hexdigest()))
    return np.stack(outputs), provenance


def preview(out, ids, rgb, raw, baseline, refined, k, pose, scale, selected, eligible):
    cols = len(ids)
    h, w = raw.shape[-2:]
    canvas = Image.new("RGB", (3*w, 2*(h+24)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, f in enumerate(ids):
        img = rgb[i].copy()
        img[selected[i]] = (255, 220, 0)
        img[eligible[i]] = (60, 180, 255)
        img[np.abs(refined[i]-baseline[i])*scale >= PASS_TOL_M] = (255, 0, 0)
        x, y = i%3*w, i//3*(h+24)
        canvas.paste(Image.fromarray(img), (x, y+24))
        draw.text((x+5, y+5), f"Frame {f}: yellow candidate, blue eligible, red moved", fill="black")
    canvas.save(out / "candidate_movement.png")
    n = cols*h*w
    world = {name: np.concatenate([unproject(z, kk, pp) for z, kk, pp in zip(maps, k, pose)])
             for name, maps in (("raw", raw), ("C002d", baseline), ("linear_pass04", refined))}
    assert len(world["raw"]) == n
    color = rgb.reshape(-1, 3)
    for name, points in world.items():
        write_cloud(out / f"{name}_six_views.ply", points, color)
    marked = rgb.copy()
    marked[selected] = (255, 220, 0)
    marked[np.abs(refined-baseline)*scale >= PASS_TOL_M] = (255, 0, 0)
    write_cloud(out / "linear_pass04_six_views_marked.ply", world["linear_pass04"], marked.reshape(-1, 3))
    view = pose[0].copy()
    view[:, 3] += np.array([-0.10, 0, 0.01], np.float32)
    canvas = Image.new("RGB", (3*w, 2*(h+24)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, (name, points) in enumerate(world.items()):
        for i, p in enumerate((pose[0], view)):
            img = render(points, color, k[0], p, (h,w))
            x, y = j*w, i*(h+24)
            canvas.paste(Image.fromarray(img), (x, y+24))
            draw.text((x+5, y+5), f"{name} | {'offset view' if i else 'frame 78 view'}", fill="black")
    canvas.save(out / "merged_preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D007-kitti-linear-transfer-001")
    args = parser.parse_args()
    solve = path_solver(args.solver)
    verified = verify_paths(solve)
    cache = P25 / "R512/prediction.npz"
    p25 = json.loads((P25 / "manifest.json").read_text())
    records = p25["frames"]
    ids = [int(Path(r["source"]).stem) for r in records]
    with np.load(cache) as d:
        raw, rgb, confidence, k = [d[key] for key in ("raw","rgb","confidence","model_K")]
        pose = d["model_pose"][:, :3]
    assert len(raw) == len(ids) == 6 and np.isfinite(raw).all() and (raw > 0).all()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    scaler, model, names = train_linear()
    joblib.dump(dict(scaler=scaler, classifier=model, features=names, hypersim_frames=FRAMES),
                out / "linear.joblib")
    baseline, refined, masks, eligibility, audits = [], [], [], [], []
    kernel = np.ones((5, 5), np.uint8)
    for f, img, z, conf in zip(ids, rgb, raw, confidence):
        dilation = cv2.dilate(z, kernel, borderType=cv2.BORDER_REPLICATE)
        erosion = cv2.erode(z, kernel, borderType=cv2.BORDER_REPLICATE)
        selected = ((dilation - erosion) / np.maximum(z, 1e-6)) > 0.03
        target, anchor, _ = find_anchors(img, selected)
        direct = anchor >= 0
        start = z.copy()
        start.ravel()[target[direct]] += (z.ravel()[anchor[direct]] - z.ravel()[target[direct]]) * (
            1 - 2 ** -C002D_PASSES)
        cutoff = float(np.quantile(conf, .05))
        eligible = selected & (conf <= cutoff)
        cand, orphan = candidates(img, z, selected, target, anchor, eligible, solve)
        near, far = build_features(cand, img, z, conf)
        features, _ = input_features(near, far, cand["available"])
        action = np.where(cand["available"], model.decision_function(scaler.transform(features)),
                          -np.inf).argmax(axis=1)
        ids_flat = cand["target_flat"]
        final = start.copy()
        final.ravel()[ids_flat] += FRAC * (cand["candidate_depth_m"][np.arange(len(action)), action]
                                          - start.ravel()[ids_flat])
        assert np.array_equal(final[~(orphan & eligible)], start[~(orphan & eligible)])
        baseline.append(start)
        refined.append(final)
        masks.append(selected)
        eligibility.append(orphan & eligible)
        np.savez_compressed(out / f"frame_{f:02d}_directions.npz", **cand, action=action,
                            selected=selected, directly_anchored=selected & ~orphan, eligible=orphan & eligible)
        count = np.bincount(action, minlength=3)
        record = dict(frame=f, candidates=int(selected.sum()), c002d_anchors=int(direct.sum()),
                      confidence_p05=cutoff, svm_candidates=len(ids_flat), keep=int(count[0]),
                      near=int(count[1]), far=int(count[2]))
        audits.append(record)
        print(record, flush=True)
    baseline, refined, masks, eligibility = map(np.stack, (baseline, refined, masks, eligibility))
    gt, gt_inputs = sparse_reference(rgb, records, raw.shape[-2:])
    valid = np.isfinite(gt) & (gt > 0)
    scale = float(np.median(gt[0][valid[0]] / raw[0][valid[0]]))
    moves = np.abs(refined-baseline)*scale >= PASS_TOL_M
    changed = np.abs(refined-raw)*scale >= PASS_TOL_M
    rows = []
    for i, frame in enumerate(ids):
        for name, values in (("raw", raw), ("C002d", baseline), ("linear_pass04", refined)):
            error = np.abs(values[i]*scale-gt[i])
            for group, mask in (("all_lidar", valid[i]), ("final_changed", valid[i] & changed[i]),
                                ("linear_changed", valid[i] & moves[i])):
                rows.append(dict(frame=frame, scale_calibration=i==0, model=name, area=group,
                                 points=int(mask.sum()), mae_m=float(error[mask].mean()) if mask.any() else None))
    write_csv(out / "lidar_metrics.csv", rows)
    write_csv(out / "decision_counts.csv", audits)
    np.savez_compressed(out / "depths.npz", frames=ids, raw=raw, c002d=baseline, linear_pass04=refined,
                        rgb=rgb, confidence=confidence, intrinsics=k, world_to_camera=pose,
                        gt_z_m=gt, lidar_valid=valid, scale=scale,
                        linear_moved_1mm=moves, final_moved_1mm=changed)
    preview(out, ids, rgb, raw, baseline, refined, k, pose, scale, masks, eligibility)
    summary = {}
    for name in ("raw", "C002d", "linear_pass04"):
        summary[name] = {}
        for group in ("all_lidar","final_changed","linear_changed"):
            r = [x for x in rows if x["model"]==name and x["area"]==group and not x["scale_calibration"]
                 and x["points"]]
            n = sum(x["points"] for x in r)
            summary[name][group] = dict(points=n, mae_m=sum(x["mae_m"]*x["points"] for x in r)/n if n else None)
    (out / "manifest.json").write_text(json.dumps(dict(
        code="D007", status="completed", clip="KITTI Raw 2011_09_26_drive_0005_sync", frames=ids,
        method="C002d fixed anchors 7 passes, then D003 linear SVC + D004 bottom 5% + D005 4 passes",
        model_training="D001 oracle from Hypersim ai_001_001 frames 10/20/30, equal frame weights",
        point_units="VGGT-Omega joint model-relative world",
        reference="KITTI same-index sparse Velodyne, calibrated center crop; no densification",
        scale_from_raw_frame=ids[0], scale_for_metrics=scale, lidar_metrics=summary,
        inference_cache_sha256=sha(cache), hyp_candidates={str(f):sha(D001/f"frame_{f:02d}/candidates.npz") for f in FRAMES},
        script_sha256=sha(Path(__file__)), path_solver_sha256=sha(Path(__file__).with_suffix(".cpp").with_name("D007_direction_paths.cpp")),
        reference_provenance=gt_inputs, engine_verified_hypersim_samples=verified,
        linear_moved_1mm=int(moves.sum()), cumulative_moved_1mm=int(changed.sum())),
        indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
