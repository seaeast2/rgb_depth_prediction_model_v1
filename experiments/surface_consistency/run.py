"""Fit one world-space cylinder with depth points and optional tangent rays."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares

FIT = (0, 1, 2, 3)
TEST = (4, 5)
# Manual center at each end, inclusive row interval, half-width, excluded rail rows.
ANNOTATIONS = [
    (245.0, 245.5, 158, 189, 1.6, (174, 178)),
    (217.6, 219.0, 158, 195, 1.8, (180, 185)),
    (187.6, 189.2, 160, 203, 1.8, (185, 192)),
    (154.3, 155.2, 161, 212, 2.1, (191, 197)),
    (112.8, 114.0, 177, 224, 2.25, (197, 205)),
    (63.1, 64.1, 178, 239, 2.6, (205, 216)),
]


def camera_rays(camera, h, w):
    y, x = np.indices((h, w))
    inv = np.linalg.inv(camera[:, :3])
    origin = -inv @ camera[:, 3]
    rays = np.stack([x, y, np.ones_like(x)], -1) @ inv.T
    assert np.allclose(rays @ camera[2, :3], 1)
    return origin, rays


def normal(vector):
    return vector / np.linalg.norm(vector)


def radial(vectors, direction):
    return vectors - (vectors @ direction)[..., None] * direction


def render(origin, rays, axis_point, direction, radius):
    perpendicular_rays = radial(rays, direction)
    offset = radial(origin - axis_point, direction)
    a = np.sum(perpendicular_rays**2, axis=-1)
    b = perpendicular_rays @ offset
    c = offset @ offset - radius**2
    disc = b*b - a*c
    z = (-b - np.sqrt(disc.clip(min=0))) / np.maximum(a, 1e-15)
    return np.where((disc >= 0) & (z > 0) & (a > 1e-15), z, np.nan)


def edge_rays(camera, y, left, right):
    x = np.column_stack([left, right]).ravel()
    rows = np.repeat(y, 2)
    return np.column_stack([x, rows, np.ones(len(x))]) @ np.linalg.inv(camera[:, :3]).T


def kitti_frames():
    source = Path("results/infinidepth-multiview-001")
    frames = []
    for index, (top, bottom, start, end, width, excluded) in enumerate(ANNOTATIONS):
        file = source / f"kitti-{index:02}.npz"
        with np.load(file) as data:
            rgb, depth, camera = (data[k] for k in ("rgb", "depth", "camera"))
        origin, rays = camera_rays(camera, *depth.shape)
        y = np.arange(start, end + 1)
        y = y[(y < excluded[0]) | (y > excluded[1])]
        center = np.interp(y, [start, end], [top, bottom])
        mask = np.zeros(depth.shape, bool)
        mask[y] = np.abs(np.arange(depth.shape[1]) - center[:, None]) <= width
        frames.append(dict(rgb=rgb, depth=depth, camera=camera, origin=origin, rays=rays,
                           mask=mask, y=y, tangents=edge_rays(camera, y, center-width, center+width),
                           source=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    return frames


def synthetic(seed, radius, span):
    rng = np.random.default_rng(seed)
    h, w = 180, 288
    p = np.array([0.06, 0., 4.0])
    v = normal(np.array([.12, 1., .05]))
    frames = []
    for i, x in enumerate(np.linspace(-span, span, 6)):
        origin = np.array([x, 0, .045*i])
        k = np.array([[245, 0, w/2], [0, 245, h/2], [0, 0, 1]])
        camera = np.column_stack([k, -k @ origin])
        origin, rays = camera_rays(camera, h, w)
        gt = render(origin, rays, p, v, radius)
        y, u = np.indices(gt.shape)
        rows = (y >= 22) & (y < 158)
        mask = np.isfinite(gt) & rows
        gt = np.where(mask, gt, 5.4 + .001*u - origin[2])
        rgb = np.stack([95 + 17*np.sin(u/13), 103 + 16*np.cos(y/11),
                        120 + 12*np.sin((u+y)/15)], -1).astype(np.uint8)
        rgb[mask] = np.column_stack([155 + 30*np.sin(y[mask]/8),
                                    78 + 18*np.sin(y[mask]/8), 47+0*y[mask]])
        depth = gt + rng.normal(0, .006, gt.shape)
        depth[mask] += .05*np.sin(y[mask]/8 + .4*i) + .021*(i-2.5)
        row_ids = np.flatnonzero(mask.any(axis=1))
        left = np.argmax(mask[row_ids], axis=1) - .5
        right = w - np.argmax(mask[row_ids, ::-1], axis=1) - .5
        frames.append(dict(rgb=rgb, depth=depth, gt=gt, camera=camera, origin=origin, rays=rays,
                           mask=mask, y=row_ids, tangents=edge_rays(camera, row_ids, left, right)))
    return frames, (p, v, radius)


def fit(frames, indices, with_edges):
    data = []
    for i in indices:
        f = frames[i]
        mask = f["mask"]
        # Keep the center of the horizontal cross-section for the point term.
        support = mask & np.roll(mask, 1, axis=1) & np.roll(mask, -1, axis=1)
        if not support.any():
            support = mask
        points = f["origin"] + f["rays"][support] * f["depth"][support, None]
        z = float(np.median(f["depth"][support]))
        focal = np.linalg.norm(f["camera"][0, :3] -
                               (f["camera"][0, :3] @ f["camera"][2, :3]) * f["camera"][2, :3])
        data.append((points, f["origin"], f["tangents"], z / focal))
    points = np.concatenate([entry[0] for entry in data])
    midpoint = np.median(points, axis=0)
    _, _, basis = np.linalg.svd(points - midpoint, full_matrices=False)
    direction = basis[0]
    other = basis[1:].T
    pixel = float(np.median([entry[-1] for entry in data]))
    guess_radius = pixel * 2
    length = max(np.ptp((points - midpoint) @ direction), 10*pixel)

    def unpack(params):
        return (midpoint + other @ params[:2], normal(direction + other @ params[2:4]),
                np.exp(params[-1]) * pixel)

    def residual(params):
        p, v, radius = unpack(params)
        output = []
        for points, origin, tangents, scale in data:
            distance = np.linalg.norm(radial(points - p, v), axis=1)
            output.append((distance - radius) / scale / np.sqrt(len(points)))
            if with_edges:
                n = np.cross(tangents, v)
                ray_distance = np.abs(n @ (origin - p)) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
                output.append(2*(ray_distance - radius) / scale / np.sqrt(len(n)))
        # A weak radius prior stabilizes cases with one narrow view.
        output.append(np.array([.15*np.log(radius/guess_radius)]))
        return np.concatenate(output)

    limit = max(length*.4, 5*pixel)
    bounds = ([-limit, -limit, -2, -2, np.log(.45)], [limit, limit, 2, 2, np.log(15)])
    starts = [np.array([u, v, 0, 0, np.log(2.)]) for u, v in
              [(0., 0.), (pixel, 0.), (-pixel, 0.), (0., pixel), (0., -pixel)]]
    solutions = [least_squares(residual, x, bounds=bounds, loss="huber", f_scale=.28,
                               max_nfev=200) for x in starts]
    best = min(solutions, key=lambda item: item.cost)
    return unpack(best.x), float(best.cost), bool(best.success)


def ply(path, xyz, rgb):
    dtype = np.dtype([(s, "<f4") for s in "xyz"] + [(s, "u1") for s in ("red","green","blue")])
    vertices = np.empty(len(xyz), dtype=dtype)
    assert len(xyz) and np.isfinite(xyz).all()
    for i, field in enumerate(dtype.names):
        vertices[field] = xyz[:, i] if i < 3 else rgb[:, i-3]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\n"
              "property uchar blue\nend_header\n").encode()
    with path.open("xb") as stream:
        stream.write(header)
        vertices.tofile(stream)
    assert path.stat().st_size == len(header) + vertices.nbytes


def evaluate(frames, model, directory, gt_model=None):
    directory.mkdir()
    rows, clouds, colors, scene_clouds, scene_colors = [], [], [], [], []
    palette = np.array([[58,145,238], [247,140,30]], np.uint8)
    predictions = {}
    for color, idx in zip(palette, TEST):
        f = frames[idx]
        mask = f["mask"]
        depth = f["depth"]
        corrected = depth.copy()
        valid = np.zeros_like(mask)
        predicted_mask = mask.copy()
        if model is not None:
            surface = render(f["origin"], f["rays"], *model)
            predicted_mask = np.isfinite(surface)
            predicted_mask[~np.isin(np.arange(mask.shape[0]), f["y"])] = False
            # Protect the outermost horizontal silhouette pixels.
            core = mask & np.roll(mask, 1, axis=1) & np.roll(mask, -1, axis=1)
            valid = core & predicted_mask
            corrected[valid] = surface[valid]
        else:
            # Baseline silhouette from the nearest depth discontinuity is not measured.
            core = mask & np.roll(mask, 1, axis=1) & np.roll(mask, -1, axis=1)
        points = f["origin"] + f["rays"] * corrected[..., None]
        clouds.append(points[mask])
        colors.append(np.broadcast_to(color, points[mask].shape))
        scene_clouds.append(points.reshape(-1, 3))
        scene_colors.append(f["rgb"].reshape(-1, 3))
        rows.append(dict(frame=idx, applied=int(valid.sum()), pole_pixels=int(mask.sum()),
                         background_changed=int((corrected[~mask]!=depth[~mask]).sum())))
        if model is not None:
            pred = predicted_mask[f["y"]]
            true = mask[f["y"]]
            a = np.count_nonzero(pred & true)
            rows[-1]["silhouette_iou"] = float(a / np.count_nonzero(pred | true))
            a, b = (item ^ binary_erosion(item) for item in (predicted_mask, mask))
            rows[-1]["edge_f1"] = float(2*np.count_nonzero(a & b) / (a.sum()+b.sum()))
        if "gt" in f:
            error = abs(corrected - f["gt"])
            rows[-1].update(mae=float(error[mask].mean()), core_mae=float(error[core].mean()),
                            boundary_mae=float(error[mask & ~core].mean()))
        np.savez_compressed(directory / f"frame-{idx}.npz", depth=corrected, applied=valid,
                            mask=mask, projected=predicted_mask)
        predictions[idx] = predicted_mask
    ply(directory / "pole.ply", np.concatenate(clouds), np.concatenate(colors))
    ply(directory / "scene.ply", np.concatenate(scene_clouds), np.concatenate(scene_colors))
    result = dict(frames=rows)
    if model is not None:
        p, v, radius = model
        result["cylinder"] = dict(point=p.tolist(), axis=v.tolist(), radius=float(radius))
        if gt_model is not None:
            pc, vc, rc = gt_model
            result.update(radius_error_m=float(abs(radius-rc)),
                          axis_angle_deg=float(np.degrees(np.arccos(np.clip(abs(v @ vc),0,1)))),
                          axis_offset_m=float(np.linalg.norm(radial(pc-p,v))))
    return result, clouds, predictions


def comparison(frames, directory, payload, gt_model=None):
    rows = 2
    fig, axes = plt.subplots(rows, 4, figsize=(13, 6.4), layout="constrained")
    points0 = np.concatenate(payload["E1"][0])
    f = frames[TEST[0]]
    # Vertical axis follows the observed pole; side view uses the viewing ray.
    axis = gt_model[1].copy() if gt_model is not None else normal(f["camera"][1,:3] -
        (f["camera"][1,:3] @ f["camera"][2,:3]) * f["camera"][2,:3])
    if axis @ f["camera"][1, :3] < 0:
        axis *= -1
    view = normal(radial(points0.mean(0)-f["origin"], axis))
    center = points0.mean(0)
    y, x = np.nonzero(f["mask"])
    all_points = np.concatenate([np.concatenate(item[0]) for item in payload.values()])-center
    all_side = all_points @ view
    vertical = all_points @ axis
    for col, (label, (clouds, predictions)) in enumerate(payload.items()):
        ax = axes[0, col]
        ax.imshow(f["rgb"])
        ax.contour(f["mask"], levels=[.5], colors=["lime"], linewidths=.7)
        if label != "E1":
            ax.contour(predictions[TEST[0]], levels=[.5], colors=["magenta"], linewidths=.7)
        ax.set(xlim=(x.min()-12, x.max()+12), ylim=(y.max()+3, y.min()-3), title=label)
        ax.axis("off")
        ax = axes[1, col]
        for cloud, color in zip(clouds, ("#3a91ee", "#f78c1e")):
            dx = cloud-center
            ax.scatter(dx @ view, dx @ axis, s=4, alpha=.6, c=color)
        ax.set(xlim=(all_side.min()*1.1-.001, all_side.max()*1.1+.001),
               ylim=(vertical.max()+.04*np.ptp(vertical), vertical.min()-.04*np.ptp(vertical)),
               xlabel="Depth along viewing direction")
        if col == 0:
            ax.set_ylabel("Along pole / camera vertical")
    fig.suptitle(f"{directory.name} | Green: annotated silhouette / Magenta: projected cylinder\n"
                 "Side view of held-out frames 4 (blue) and 5 (orange)")
    fig.savefig(directory / "comparison.png", dpi=145)
    plt.close(fig)


def execute(frames, directory, gt_model=None):
    directory.mkdir()
    result, payload = {}, {}
    for label, ids, outline in [("E1", (), False), ("E2", (0,), True),
                                ("E3", FIT, False), ("E4", FIT, True)]:
        model, cost, converged = fit(frames, ids, outline) if ids else (None, None, None)
        metrics, clouds, predictions = evaluate(frames, model, directory / label, gt_model)
        result[label] = dict(**metrics, fit_cost=cost, optimizer_success=converged, fit_frames=ids)
        payload[label] = clouds, predictions
    comparison(frames, directory, payload, gt_model)
    if gt_model is not None:
        gp, gv, gr = gt_model
        (directory / "ground_truth.json").write_text(json.dumps(
            dict(point=gp.tolist(), axis=gv.tolist(), radius_m=gr), indent=2))
        points, rgb = [], []
        for i in TEST:
            f = frames[i]
            mask = f["mask"]
            points.append(f["origin"] + f["rays"][mask]*f["gt"][mask,None])
            rgb.append(f["rgb"][mask])
        ply(directory / "ground-truth-pole.ply", np.concatenate(points), np.concatenate(rgb))
    (directory / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    real = kitti_frames()
    (root / "E0.json").write_text(json.dumps(dict(
        fit=FIT, test=TEST, kitti_annotations=ANNOTATIONS,
        source=[dict(file=f["source"], sha256=f["sha256"]) for f in real],
        kitti_scale="VGGT-O relative", synthetic_scale="meters",
    ), indent=2))
    execute(real, root / "KITTI")
    for seed, radius, span in [(113, .045, .18), (211, .09, .46), (307, .028, .33)]:
        frames, gt = synthetic(seed, radius, span)
        execute(frames, root / f"Synthetic-{seed}", gt)
