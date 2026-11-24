"""Merge joint VGGT-Omega views and compare fixed-pose correction variants."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from B002_depth_snap import DT
from C001_confidence_error import sha, write_csv
from C002_cnn_confidence import ROOT
from D001_anchor_direction_oracle import BASE

FRAMES = (0, 10, 20, 30)
C001 = ROOT / "results/C001-confidence-error-001"
D005 = ROOT / "results/D005-partial-anchor-moves-002"
VARIANTS = ("raw", "c002d", "tree_pass04", "linear_pass04", "rbf_pass04")
OTHERS = VARIANTS[1:]
CHANGED_M = 0.001


def unproject(depth, k, world_to_camera):
    y, x = np.indices(depth.shape)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T
    camera = rays * depth[..., None]
    return ((camera - world_to_camera[:, 3]) @ np.linalg.inv(world_to_camera[:, :3]).T).reshape(-1, 3)


def project(world, k, pose, shape):
    camera = world @ pose[:, :3].T + pose[:, 3]
    z = camera[:, 2]
    visible = np.isfinite(camera).all(axis=1) & (z > 1e-6)
    image = camera @ k.T
    uv = image[:, :2] / np.where(visible, z, 1.0)[:, None]
    h, w = shape
    visible &= (uv[:, 0] >= -0.5) & (uv[:, 0] < w - 0.5)
    visible &= (uv[:, 1] >= -0.5) & (uv[:, 1] < h - 0.5)
    x, y = np.rint(np.where(visible[:, None], uv, 0)).astype(np.int64).T
    pixel = np.clip(y, 0, h-1) * w + np.clip(x, 0, w-1)
    return z, pixel, visible


def write_cloud(path, points, colors):
    n = len(points)
    assert np.isfinite(points).all()
    values = np.empty(n, dtype=DT)
    for i, name in enumerate("xyz"):
        values[name] = points[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        values[name] = colors[:, i]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with path.open("xb") as file:
        file.write(header)
        values.tofile(file)
    assert path.stat().st_size == len(header) + values.nbytes


def agreement(points, depths, intrinsics, poses, scale):
    """Compare reprojection on the same source pixels, with a fixed raw visibility proxy."""
    rows = []
    shape = depths["raw"].shape[-2:]
    flats = {mode: z.reshape(len(FRAMES), -1) for mode, z in depths.items()}
    changed = np.logical_or.reduce([np.abs(flats[key] - flats["raw"]) * scale >= CHANGED_M
                                    for key in OTHERS])
    for src, frame in enumerate(FRAMES):
        for dst, target_frame in enumerate(FRAMES):
            if dst == src:
                continue
            projections = {mode: project(points[mode][src], intrinsics[dst], poses[dst], shape)
                           for mode in VARIANTS}
            zr, pr, visible = projections["raw"]
            ref = flats["raw"][dst, pr]
            # Approximate mutual visibility with raw agreement and a common valid support.
            raw_support = visible & (np.abs(zr - ref) <= 0.05 * np.minimum(zr, ref))
            shared = raw_support & np.logical_and.reduce([data[2] for data in projections.values()])
            relevant = changed[src] | changed[dst, pr]
            for area, mask in (("shared", shared), ("near_corrections", shared & relevant)):
                for mode, (z, pixel, _) in projections.items():
                    err = np.abs(z[mask] - flats[mode][dst, pixel[mask]]) * scale * 100
                    rows.append(dict(source_frame=frame, target_frame=target_frame, region=area,
                                     method=mode, pixels=int(mask.sum()),
                                     abs_z_gap_cm=float(err.mean()) if err.size else None,
                                     sum_abs_z_gap_cm=float(err.sum())))
    return rows


def render(world, colors, k, pose, image_shape):
    z, pix, visible = project(world, k, pose, image_shape)
    idx = np.flatnonzero(visible)
    order = np.lexsort((z[idx], pix[idx]))
    nearest = idx[order]
    _, first = np.unique(pix[nearest], return_index=True)
    chosen = nearest[first]
    result = np.full((np.prod(image_shape), 3), 29, np.uint8)
    result[pix[chosen]] = colors[chosen]
    return result.reshape(*image_shape, 3)


def merged_preview(path, points, rgb, intrinsics, poses):
    h, w = rgb.shape[1:3]
    k = intrinsics[0].copy()
    # One shared side-offset camera, derived from frame 0 for all panels.
    look = poses[0].copy()
    angle = cv2.Rodrigues(np.array([0, np.deg2rad(-9), 0], np.float64))[0]
    look = angle @ look
    look[:, 3] += np.array([-0.10, 0.015, 0.02])
    captions = ("Joint raw", "C002d", "Tree 4 passes", "Linear SVM 4 passes", "RBF SVM 4 passes")
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), constrained_layout=True)
    for j, (key, caption) in enumerate(zip(VARIANTS, captions)):
        world = points[key].reshape(-1, 3)
        for i, pose in enumerate((poses[0], look)):
            axes[i, j].imshow(render(world, rgb.reshape(-1, 3), k, pose, (h, w)))
            axes[i, j].set_title(caption if i == 0 else "Offset view")
            axes[i, j].axis("off")
    fig.savefig(path, dpi=115)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/D006-joint-four-view-001")
    args = parser.parse_args()
    run = args.run
    joint = run / "joint_inference/predictions.npz"
    joint_manifest = run / "joint_inference/manifest.json"
    old_metadata = json.loads((C001 / "manifest.json").read_text())
    new_metadata = json.loads(joint_manifest.read_text())
    assert tuple(item["frame"] for item in new_metadata["frames"]) == FRAMES
    assert old_metadata["checkpoint_sha256"] == new_metadata["checkpoint_sha256"]
    scale = old_metadata["gt_scale"]
    with np.load(joint) as data, np.load(C001 / "evaluation_arrays.npz") as ref:
        raw, rgb, k, poses, confidence = (data[x] for x in (
            "depth", "rgb", "intrinsics", "extrinsics", "confidence"
        ))
        for name, value in (("camera_z_pred_m", raw * scale), ("intrinsics", k),
                            ("extrinsics", poses), ("confidence", confidence)):
            assert np.array_equal(ref[name], value), name
        gt, valid, edge = (ref[name] for name in ("camera_z_gt_m", "valid", "gt_boundary"))
    frames_depth = {key: [raw[0]] for key in OTHERS}
    marked_orphan = [np.zeros(raw.shape[1:], bool)]
    sources = {}
    for i, frame in enumerate(FRAMES[1:], start=1):
        file = D005 / f"frame_{frame:02d}/depths.npz"
        older = BASE / f"frame_{frame:02d}/depths.npz"
        with np.load(file) as data, np.load(older) as parent:
            base = data["baseline_m"]
            assert np.array_equal(parent["passes_depth_m"][0], raw[i] * scale)
            assert np.array_equal(parent["passes_depth_m"][-1], base)
            orphan = data["orphan"]
            maps = {"c002d": base, **{f"{m}_pass04": data[f"{m}_pass_04_depth_m"]
                                     for m in ("tree", "linear", "rbf")}}
            for key, depth in maps.items():
                # Keep the exact newly inferred values at pixels with no correction.
                frames_depth[key].append(np.where(depth == raw[i] * scale, raw[i], depth / scale))
            assert all(np.array_equal(maps[key][~orphan], base[~orphan]) for key in OTHERS[1:])
            marked_orphan.append(orphan)
        sources[str(frame)] = dict(c002d_sha256=sha(older), d005_sha256=sha(file))
    depths = {"raw": raw, **{key: np.stack(maps) for key, maps in frames_depth.items()}}
    assert all(np.array_equal(d[0], raw[0]) for d in depths.values())
    points = {key: np.stack([unproject(d, km, pm) for d, km, pm in zip(maps, k, poses)])
              for key, maps in depths.items()}
    out = run / "comparison"
    out.mkdir(exist_ok=False)
    colors = rgb.reshape(-1, 3)
    for key, cloud in points.items():
        write_cloud(out / f"{key}_four_views.ply", cloud.reshape(-1, 3), colors)
    for key in OTHERS[1:]:
        marked = rgb.copy()
        marked[np.stack(marked_orphan)] = [255, 220, 0]
        marked[np.abs(depths[key] - depths["c002d"]) * scale >= CHANGED_M] = [255, 0, 0]
        write_cloud(out / f"{key}_four_views_marked.ply", points[key].reshape(-1, 3), marked.reshape(-1, 3))
    for i, frame in enumerate(FRAMES):
        np.savez_compressed(out / f"frame_{frame:02d}_depth_maps.npz", rgb=rgb[i], confidence=confidence[i],
                            intrinsics=k[i], world_to_camera=poses[i], gt_scale=scale,
                            **{name: depth[i] for name, depth in depths.items()})
    merged_preview(out / "merged_preview.png", points, rgb, k, poses)
    reprojection = agreement(points, depths, k, poses, scale)
    write_csv(out / "reprojection_pairs.csv", reprojection)
    summary = {}
    for mode, d in depths.items():
        err = np.abs(d * scale - gt)
        summary[mode] = dict(
            gt_10_20_30_mae_cm=float(np.mean([err[i][valid[i]].mean() * 100 for i in (1, 2, 3)])),
            gt_10_20_30_boundary_mae_cm=float(np.mean([err[i][valid[i] & edge[i]].mean() * 100 for i in (1, 2, 3)])),
        )
        for region in ("shared", "near_corrections"):
            rows = [r for r in reprojection if r["method"] == mode and r["region"] == region]
            count = sum(r["pixels"] for r in rows)
            summary[mode][f"reprojection_{region}_pixels"] = count
            summary[mode][f"reprojection_{region}_mae_cm"] = (
                sum(r["sum_abs_z_gap_cm"] for r in rows) / count if count else None
            )
    (out / "manifest.json").write_text(json.dumps(dict(
        code="D006", status="completed", scene="ai_001_001", joint_forward_frames=FRAMES,
        coordinate_system="VGGT-Omega joint world frame; PLY/NPZ depth in model-relative units",
        evaluation_scale=scale, points_per_view=raw[0].size, total_points=raw.size,
        frame0="same joint depth for all variants; GT calibration frame, not scored",
        preview="shared frame-0 camera and offset view, point z-buffer",
        reprojection="12 ordered pairs; raw 5% depth agreement as visibility proxy, same source support across methods",
        reprojection_near_corrections="one or both matched raw pixels moved >=1 mm in at least one method",
        joint_numerical_identity="C001 raw depth (with scale), confidence, K and world-to-camera bitwise identical",
        corrected_inputs=sources, new_joint_manifest_sha256=sha(joint_manifest),
        joint_predictions_sha256=sha(joint), script_sha256=sha(Path(__file__)), metrics=summary),
        indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
