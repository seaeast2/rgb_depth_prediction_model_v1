"""Grid search of local plane protection, confidence gating, and partial movement."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from C001_confidence_error import sha, write_csv
from C002d_fixed_rgb_anchor import find_anchors
from D002_anchor_direction_tree import D001, ROOT
from D004_confidence_gate import sloped_surface_proxy
from D006_joint_view_comparison import project, render, unproject, write_cloud
from D007_kitti_linear_transfer import candidates, input_features, build_features, path_solver

HYP = ROOT / "results/D006-joint-four-view-001"
C001 = ROOT / "results/C001-confidence-error-001"
D003 = ROOT / "results/D003-anchor-direction-svm-001"
D007 = ROOT / "results/D007-kitti-linear-transfer-001"
TOLS = (0.005, 0.01, 0.02)
QUANTILES = (0.025, 0.05, 0.10)
FRACTIONS = (0.50, 0.75, 0.9375)
GUARD_RATIO = 1.05
ROAD_POLYGON = np.array([[245, 241], [360, 214], [447, 208], [447, 254], [245, 254]], np.int32)
CONDITIONS = list(itertools.product(TOLS, QUANTILES, FRACTIONS))
BASELINE_LABELS = ("raw", "c002d", "previous_linear")


def local_range(z):
    kernel = np.ones((5, 5), np.uint8)
    kwargs = dict(borderType=cv2.BORDER_REPLICATE)
    return (cv2.dilate(z, kernel, **kwargs) - cv2.erode(z, kernel, **kwargs)) / z


def plane_errors(z, selected):
    """Relative Z residual at the center and the seventh-best surrounding pixel."""
    h, w = z.shape
    interior = np.zeros(z.shape, bool)
    interior[1:-1, 1:-1] = selected[1:-1, 1:-1]
    ys, xs = np.nonzero(interior)
    offsets = np.array([(dy, dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx])
    yy, xx = ys[:, None] + offsets[:, 0], xs[:, None] + offsets[:, 1]
    samples = z[yy, xx].astype(np.float64)
    center = z[ys, xs].astype(np.float64)
    design = np.column_stack((offsets[:, 1], offsets[:, 0], np.ones(8)))
    best = np.full(len(xs), np.inf)
    center_error = np.full(len(xs), np.inf)
    for heldout in range(8):
        fit = np.arange(8) != heldout
        coeff = (1 / samples[:, fit]) @ np.linalg.pinv(design[fit]).T
        inverse = coeff @ design.T
        # |Z - (1/r)| / Z = |1 - 1/(r*Z)|, for positive inverse depth.
        terms = np.divide(1, inverse * samples, out=np.full_like(inverse, np.inf), where=inverse > 0)
        residual = np.partition(np.abs(1 - terms), kth=6, axis=1)[:, 6]
        predicted_center_ratio = np.divide(1, coeff[:, 2] * center, out=np.full_like(center, np.inf),
                                           where=coeff[:, 2] > 0)
        replace = residual < best
        best[replace] = residual[replace]
        center_error[replace] = np.abs(1 - predicted_center_ratio[replace])
    support = np.full(z.shape, np.inf)
    middle = np.full(z.shape, np.inf)
    support[ys, xs] = best
    middle[ys, xs] = center_error
    return support, middle


def load_hypersim():
    joint = HYP / "joint_inference/predictions.npz"
    ref = C001 / "evaluation_arrays.npz"
    with np.load(joint) as a, np.load(ref) as b:
        raw, rgb, conf, pose, k = (a[key] for key in ("depth", "rgb", "confidence", "extrinsics", "intrinsics"))
        gt, valid, edge = (b[key] for key in ("camera_z_gt_m", "valid", "gt_boundary"))
    scale = json.loads((C001 / "manifest.json").read_text())["gt_scale"]
    baseline, previous, goal = raw.copy(), raw.copy(), raw.copy()
    hashes = dict(joint=sha(joint), ground_truth=sha(ref))
    for i, frame in enumerate((10, 20, 30), 1):
        save = HYP / f"comparison/frame_{frame:02d}_depth_maps.npz"
        source = D003 / f"frame_{frame:02d}/linear.npz"
        with np.load(save) as d, np.load(source) as svm:
            baseline[i] = d["c002d"]
            previous[i] = d["linear_pass04"]
            z = svm["depth_m"]
            goal[i] = np.where(z == raw[i]*scale, raw[i], z/scale)
        hashes[str(frame)] = dict(depth_maps=sha(save), linear_source=sha(source))
    planar = np.stack([sloped_surface_proxy(z, v, e) for z, v, e in zip(gt, valid, edge)])
    return dict(name="hypersim", frames=(0,10,20,30), raw=raw, rgb=rgb, confidence=conf, pose=pose,
                k=k, gt=gt, valid=valid, target=valid & edge, planar=valid & planar, scale=scale,
                baseline=baseline, previous=previous, goal=goal, hashes=hashes)


def load_kitti(solve):
    source = D007 / "depths.npz"
    model_path = D007 / "linear.joblib"
    with np.load(source) as d:
        raw, rgb, conf, pose, k, gt, valid, baseline, previous = (d[key] for key in (
            "raw", "rgb", "confidence", "world_to_camera", "intrinsics", "gt_z_m", "lidar_valid",
            "c002d", "linear_pass04"))
        frames, scale = tuple(d["frames"].tolist()), float(d["scale"])
    classifier = joblib.load(model_path)
    goal = baseline.copy()
    for i, (z, image, confidence) in enumerate(zip(raw, rgb, conf)):
        selected = local_range(z) > .03
        target, anchors, _ = find_anchors(image, selected)
        candidates_cache, _ = candidates(image, z, selected, target, anchors,
                                          selected & (confidence <= np.quantile(confidence, max(QUANTILES))),
                                          solve)
        near, far = build_features(candidates_cache, image, z, confidence)
        av = candidates_cache["available"]
        features, names = input_features(near, far, av)
        assert names == classifier["features"]
        scores = classifier["classifier"].decision_function(classifier["scaler"].transform(features))
        action = np.where(av, scores, -np.inf).argmax(axis=1)
        points = candidates_cache["target_flat"]
        goal[i].ravel()[points] = candidates_cache["candidate_depth_m"][np.arange(len(action)), action]
        p05 = confidence <= np.quantile(confidence, .05)
        replay = np.where(p05, baseline[i] + FRACTIONS[-1] * (goal[i] - baseline[i]), baseline[i])
        assert np.array_equal(replay, previous[i])
    road = np.zeros(raw.shape[1:], dtype=np.uint8)
    cv2.fillPoly(road, [ROAD_POLYGON], 1)
    return dict(name="kitti", frames=frames, raw=raw, rgb=rgb, confidence=conf, pose=pose,
                k=k, gt=gt, valid=valid, target=valid, planar=valid & road.astype(bool),
                scale=scale, baseline=baseline, previous=previous, goal=goal,
                hashes=dict(d007_depths=sha(source), d007_linear_classifier=sha(model_path)))


def settings_maps(data):
    raw = data["raw"]
    selected = np.stack([local_range(z) > .03 for z in raw])
    scores = [plane_errors(z, s) for z,s in zip(raw, selected)]
    combined_score = np.maximum(np.stack([s[0] for s in scores]), np.stack([s[1] for s in scores]))
    cutoffs = {q: np.quantile(data["confidence"], q, axis=(1,2))[:, None, None] for q in QUANTILES}
    maps = dict(raw=raw, c002d=data["baseline"], previous_linear=data["previous"])
    masks = {}
    for idx, (tol, q, alpha) in enumerate(CONDITIONS, start=1):
        name = f"grid_{idx:02d}"
        protect = selected & (combined_score <= tol)
        displacement = np.where(data["confidence"] <= cutoffs[q], data["goal"] - data["baseline"], 0)
        maps[name] = np.where(protect, raw, data["baseline"] + alpha * displacement)
        masks[name] = protect
    assert all(np.array_equal(value[0], raw[0]) for value in maps.values()) if data["name"] == "hypersim" else True
    return maps, masks, selected


def camera_rays(k, shape):
    rays = []
    y, x = np.indices(shape)
    coords = np.stack((x,y,np.ones_like(x)), axis=-1)
    for camera in k:
        rays.append((coords @ np.linalg.inv(camera).T).reshape(-1,3))
    return rays


def reprojection(data, maps, selected):
    """Adjacent view agreement, frozen raw overlap and shared source pixels."""
    h, w = data["raw"].shape[-2:]
    rays = camera_rays(data["k"], (h,w))
    poses = data["pose"]
    pi = np.arange(h*w)
    pi = pi[(pi%w %4 == 0) & (pi//w %4 == 0)]
    pair_rows = []
    for s in range(len(poses)):
        for t in (s-1, s+1):
            if not 0 <= t < len(poses):
                continue
            rs, ts = poses[s][:,:3], poses[s][:,3]
            rt, tt = poses[t][:,:3], poses[t][:,3]
            directions = rays[s][pi] @ (rt @ np.linalg.inv(rs)).T
            translation = tt - rt @ np.linalg.solve(rs, ts)
            # Each candidate source Z is transformed using the same predicted poses.
            proj = {}
            for name, d in maps.items():
                camera = directions*d[s].ravel()[pi,None] + translation
                identity = np.column_stack((np.eye(3), np.zeros(3)))
                dest_z, xy, visible = project(camera, data["k"][t], identity, (h,w))
                proj[name] = (dest_z, xy, visible)
            zr, pix, visible = proj["raw"]
            target_raw = data["raw"][t].ravel()[pix]
            overlap = visible & (np.abs(zr-target_raw) <= .05*np.minimum(zr,target_raw))
            overlap &= np.logical_and.reduce([item[2] for item in proj.values()])
            overlap &= selected[s].ravel()[pi] | selected[t].ravel()[pix]
            count = int(overlap.sum())
            for name, (z, indices, _) in proj.items():
                error = np.abs(z[overlap]-maps[name][t].ravel()[indices[overlap]]) * data["scale"] * 100
                pair_rows.append(dict(method=name, source=int(data["frames"][s]), target=int(data["frames"][t]),
                                      points=count, error_sum_cm=float(error.sum())))
    return pair_rows


def metrics(data, maps, masks, selected, pair_rows):
    start = 1
    gt, scale = data["gt"], data["scale"]
    result = []
    for name, depth in maps.items():
        error = np.abs(depth*scale-gt)*100
        target = data["target"][start:]
        valid = data["valid"][start:]
        planar = data["planar"][start:]
        moved = np.abs(depth-data["raw"])*scale >= .001
        pair = [r for r in pair_rows if r["method"]==name]
        n = sum(r["points"] for r in pair)
        row = dict(method=name, plane_tol=None, confidence_quantile=None, move_fraction=None,
                   target_mae_cm=float(error[start:][target].mean()),
                   all_gt_mae_cm=float(error[start:][valid].mean()),
                   planar_mae_cm=float(error[start:][planar].mean()),
                   reproj_mae_cm=sum(r["error_sum_cm"] for r in pair)/n,
                   target_pixels=int(target.sum()), planar_pixels=int(planar.sum()),
                   reproj_pairs=n, moved_points=int(moved[start:].sum()), protected_points=0,
                   protected_target_points=0)
        if name in masks:
            tol, q, alpha = CONDITIONS[int(name.split("_")[1])-1]
            protect = masks[name][start:]
            row.update(plane_tol=tol, confidence_quantile=q, move_fraction=alpha,
                       protected_points=int(protect.sum()),
                       protected_target_points=int((protect & target).sum()))
        result.append(row)
    reference = result[0]
    for row in result:
        row["passes_guards"] = (row["planar_mae_cm"] <= GUARD_RATIO*reference["planar_mae_cm"] and
                                row["reproj_mae_cm"] <= GUARD_RATIO*reference["reproj_mae_cm"])
    return result


def select_config(rows):
    grid = [row for row in rows if row["plane_tol"] is not None]
    admissible = [row for row in grid if row["passes_guards"]]
    best = min(grid, key=lambda r: r["target_mae_cm"])["method"]
    viable = [r for r in admissible if r["target_mae_cm"] < rows[0]["target_mae_cm"]]
    guarded = min(viable, key=lambda r:r["target_mae_cm"])["method"] if viable else "raw"
    return dict(best_grid=best, selected=guarded, feasible_count=len(admissible), improving_count=len(viable))


def preview(path, data, exports, masks, selected):
    h,w = data["raw"].shape[1:]
    canvas = Image.new("RGB", (w*len(exports), 2*(h+24)), "white")
    draw = ImageDraw.Draw(canvas)
    rgbs, poses, matrices = data["rgb"], data["pose"], data["k"]
    view = poses[0].copy()
    view[:,3] += np.array([-0.10,0,0.01], np.float32)
    for col, (name, depth) in enumerate(exports.items()):
        world = np.concatenate([unproject(z,k,p) for z,k,p in zip(depth,matrices,poses)])
        colors = rgbs.reshape(-1,3)
        for row,p in enumerate((poses[0],view)):
            x,y = col*w,row*(h+24)
            pic = render(world,colors,matrices[0],p,(h,w))
            canvas.paste(Image.fromarray(pic),(x,y+24))
            draw.text((x+5,y+4),f"{name} | {'offset' if row else 'reference camera'}",fill="black")
        output = path.parent
        write_cloud(output/f"{name}.ply",world,colors)
        if name in masks:
            modified = rgbs.copy()
            modified[selected] = (255,220,0)
            modified[masks[name]] = (0,195,255)
            modified[np.abs(depth-data["raw"])*data["scale"] >= .001] = (255,0,0)
            write_cloud(output/f"{name}_marked.ply", world, modified.reshape(-1,3))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT/"results/D008-planar-gate-grid-001")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data_by_name = {d["name"]: d for d in (load_hypersim(), load_kitti(path_solver(args.solver)))}
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for domain, data in data_by_name.items():
        maps, masks, selected = settings_maps(data)
        pairs = reprojection(data,maps,selected)
        rows = metrics(data,maps,masks,selected,pairs)
        decisions = select_config(rows)
        result[domain] = dict(data=data,maps=maps,masks=masks,selected=selected,rows=rows,choice=decisions)
        folder = out/domain
        folder.mkdir()
        write_csv(folder/"grid_metrics.csv", rows)
        write_csv(folder/"reprojection_pairs.csv", pairs)
        print(domain,decisions,flush=True)
    hyp_transfer = result["hypersim"]["choice"]["selected"]
    summary = {}
    for domain, status in result.items():
        folder = out/domain
        copy = status["choice"]
        names = dict(raw="raw", c002d="c002d", previous_linear="previous_linear",
                     best_grid=copy["best_grid"], selected=copy["selected"])
        if domain == "kitti":
            names["hypersim_transfer"] = hyp_transfer
        data, maps = status["data"],status["maps"]
        exports = {name: maps[key] for name,key in names.items()}
        marks = {name: status["masks"][key] for name,key in names.items() if key in status["masks"]}
        preview(folder/"merged_preview.png",data,exports,marks,status["selected"])
        np.savez_compressed(folder/"depths.npz", **exports, frames=data["frames"], gt_scale=data["scale"],
                            plane_eval_mask=data["planar"], target_eval_mask=data["target"],
                            **{name+"_protect":v for name,v in marks.items()})
        rows = {r["method"]:r for r in status["rows"]}
        summary[domain] = dict(frames=data["frames"], scale_calibration=data["frames"][0],
                               choices=copy, selected_metrics={label:rows[key] for label,key in names.items()},
                               inputs=data["hashes"])
        print(domain,json.dumps(summary[domain]["selected_metrics"],indent=2),flush=True)
    (out/"manifest.json").write_text(json.dumps(dict(
        code="D008", status="completed", plane_tolerances=TOLS, confidence_quantiles=QUANTILES,
        movement_fractions=FRACTIONS, plane_fit="8 leave-one-out inverse-Z fits on neighbors; smallest seventh relative error; center independently checked against same tolerance",
        plane_protection="restore raw where protected; gate linear additions only; use C002d elsewhere",
        planar_eval="Hypersim: fixed GT tilted plane proxy; KITTI: fixed RGB road polygon and valid LiDAR",
        kitti_road_polygon_xy=ROAD_POLYGON.tolist(),
        primary="Hypersim GT edge and KITTI sparse LiDAR, same pixels across trials",
        guard_ratio=GUARD_RATIO, guard_baseline="raw",
        reprojection="adjacent ordered pairs, stride 4, shared raw 5% z agreement; near any original 5x5 candidate",
        no_further_split="exploratory within-domain searches; Hypersim-only choice also applied to KITTI",
        script_sha256=sha(Path(__file__)), results=summary),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
