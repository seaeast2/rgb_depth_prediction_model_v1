"""Run paired confidence ablation on the cached Hypersim ai_001_001 frames."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from B002_depth_snap import ply
from C001_confidence_error import mean, pair_errors, sha, write_csv


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/B001-inputs-001/ai_001_001/predictions.npz"
C001 = ROOT / "results/C001-confidence-error-001"
C002 = ROOT / "results/C002-cnn-confidence-001"
PLAN = ROOT / "docs/C001_vggt_omega_cnn_depth_refinement_plan.md"
FRAMES = (10, 20, 30)
SEEDS = (17, 29, 43)
MODES = ("without_confidence", "with_confidence")
PATCH = 96
STEPS = 800
MARGIN = 9
WIDTH = 24
LIMIT = 0.10


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(WIDTH, WIDTH, 3, padding=1))

    def forward(self, x):
        return x + self.convs(x)


class DepthRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(5, WIDTH, 3, padding=1), nn.ReLU(),
                                      ResidualBlock(), ResidualBlock())
        self.head = nn.Conv2d(WIDTH, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return LIMIT * self.head(self.features(x)).squeeze(1).tanh()


def schedule(edge, valid, held_out, seed):
    rng = np.random.default_rng(seed)
    train = [i for i in range(len(FRAMES)) if i != held_out]
    h, w = edge.shape[-2:]
    centers = {i: np.argwhere(edge[i] & valid[i]) for i in train}
    patches = np.empty((STEPS, 4, 3), dtype=np.int64)
    for step in range(STEPS):
        for j in range(4):
            i = int(rng.choice(train))
            if j < 2:
                y, x = centers[i][rng.integers(len(centers[i]))]
                y = np.clip(y - PATCH // 2, 0, h - PATCH)
                x = np.clip(x - PATCH // 2, 0, w - PATCH)
            else:
                y, x = rng.integers(h - PATCH + 1), rng.integers(w - PATCH + 1)
            patches[step, j] = (i, y, x)
    assert not (patches[..., 0] == held_out).any()
    return patches


def loss_terms(residual, target, weights, selected=None):
    # The residual error equals the error in corrected log depth.
    m = slice(MARGIN, -MARGIN)
    if selected is not None:
        residual = torch.where(selected, residual, 0.0)
    error = (residual - target)[:, m, m]
    weights = weights[:, m, m]
    valid = weights > 0
    valid_x = valid[:, :, 1:] & valid[:, :, :-1]
    valid_y = valid[:, 1:, :] & valid[:, :-1, :]
    if selected is not None:
        selected = selected[:, m, m]
        weights = weights * selected
        valid_x &= selected[:, :, 1:] | selected[:, :, :-1]
        valid_y &= selected[:, 1:, :] | selected[:, :-1, :]
    depth_loss = (error.abs() * weights).sum() / weights.sum().clamp_min(1)
    gradient_loss = (
        (torch.diff(error, dim=2).abs() * valid_x).sum()
        + (torch.diff(error, dim=1).abs() * valid_y).sum()
    ) / (valid_x.sum() + valid_y.sum()).clamp_min(1)
    return depth_loss, gradient_loss


def train(features, target, weights, patches, seed, device, selected=None):
    torch.manual_seed(seed)
    model = DepthRefiner().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    offsets = torch.arange(PATCH, device=device)
    patch_indices = torch.as_tensor(patches, device=device)
    log = []
    for step in range(STEPS):
        frame, y0, x0 = patch_indices[step].unbind(1)
        y = y0[:, None, None] + offsets[None, :, None]
        x = x0[:, None, None] + offsets[None, None, :]
        indices = frame[:, None, None], y, x
        batch = features[indices].permute(0, 3, 1, 2)
        optimizer.zero_grad(set_to_none=True)
        patch_selection = selected[indices] if selected is not None else None
        data_loss, gradient = loss_terms(model(batch), target[indices], weights[indices], patch_selection)
        loss = data_loss + 0.25 * gradient
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0:
            log.append(dict(step=step + 1, loss=float(loss.detach()),
                            depth=float(data_loss.detach()), gradient=float(gradient.detach())))
    return model.eval(), optimizer, log


def ownership(pred, gt, valid):
    count = correct = 0
    for axis in (0, 1):
        a, b = (slice(None, -1), slice(1, None)) if axis == 0 else (
            (slice(None), slice(None, -1)), (slice(None), slice(1, None))
        )
        ga, gb = gt[a], gt[b]
        mask = valid[a] & valid[b] & (np.abs(ga - gb) > 0.05 * np.minimum(ga, gb))
        count += 2 * int(mask.sum())
        correct += int((mask & (np.abs(pred[a] - ga) < np.abs(pred[a] - gb))).sum())
        correct += int((mask & (np.abs(pred[b] - gb) < np.abs(pred[b] - ga))).sum())
    return count, correct / count if count else None


def evaluate(rows, frame, seed, mode, pred, raw, gt, valid, areas):
    error = np.abs(pred - gt)
    difference = error - np.abs(raw - gt)
    changed = np.abs(pred - raw)
    endpoints, accuracy = ownership(pred, gt, valid)
    for area, mask in areas.items():
        mask = mask & valid
        delta = difference[mask]
        pairs = pair_errors(pred, gt, mask)
        rows.append(dict(frame=frame, seed=seed, mode=mode, area=area, pixels=int(mask.sum()),
                         mae_cm=mean(error[mask] * 100),
                         relative_error_gt5pct=mean(error[mask] > 0.05 * gt[mask]),
                         improved=mean(delta < -1e-6), worsened=mean(delta > 1e-6),
                         unchanged=mean(np.abs(delta) <= 1e-6),
                         mean_move_cm=mean(changed[mask] * 100),
                         moved_at_least_1mm=mean(changed[mask] >= 0.001),
                         adjacent_pairs=int(pairs.size), adjacent_delta_mae_cm=mean(pairs * 100),
                         ownership_endpoints=endpoints if area == "boundary" else None,
                         ownership_accuracy=accuracy if area == "boundary" else None))


def export_ply(folder, mode, pred, colors, intrinsics, extrinsics, scale, boundary, changed):
    y, x = np.indices(pred.shape)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(intrinsics).T
    # Preserve B001-inputs scene coordinates. Both Z and pose use VGGT relative units.
    xyz = (rays * (pred / scale)[..., None] - extrinsics[:, 3]) @ np.linalg.inv(extrinsics[:, :3]).T
    assert np.isfinite(xyz).all()
    keep = np.ones(pred.shape, dtype=bool)
    ply(folder / f"{mode}.ply", xyz, colors, keep)
    marked = colors.copy()
    marked[boundary] = [255, 220, 0]
    marked[changed] = [255, 0, 0]
    ply(folder / f"{mode}_marked.ply", xyz, marked, keep)


def figure(folder, rgb, gt, valid, estimates):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("RGB")
    zmin, zmax = np.quantile(gt[valid], [0.02, 0.98])
    depth_cmap = plt.colormaps["viridis"].copy()
    error_cmap = plt.colormaps["magma"].copy()
    for cmap in (depth_cmap, error_cmap):
        cmap.set_bad("#707070")
    names = ("VGGT-Omega", "CNN without confidence", "CNN with confidence")
    for j, (name, pred) in enumerate(zip(names, estimates), start=1):
        axes[0, j].imshow(np.ma.masked_where(~valid, pred), vmin=zmin, vmax=zmax, cmap=depth_cmap)
        axes[0, j].set_title(name)
        error = axes[1, j].imshow(np.ma.masked_where(~valid, np.abs(pred - gt) * 100),
                                  vmin=0, vmax=25, cmap=error_cmap)
        axes[1, j].set_title("Absolute GT error")
    depth = axes[1, 0].imshow(np.ma.masked_where(~valid, gt), vmin=zmin, vmax=zmax, cmap=depth_cmap)
    axes[1, 0].set_title("GT depth")
    fig.colorbar(depth, ax=axes[1, 0], label="Depth (m)", shrink=0.75)
    fig.colorbar(error, ax=axes[1, 1:], label="Error (cm, clipped at 25)", shrink=0.75)
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(folder / "comparison.png", dpi=115)
    plt.close(fig)


def summarize(out, rows):
    frame_rows = []
    for frame in FRAMES:
        for mode in ("raw", *MODES):
            for area in dict.fromkeys(row["area"] for row in rows):
                subset = [r for r in rows if (r["frame"], r["mode"], r["area"]) == (frame, mode, area)]
                cols = ("mae_cm", "relative_error_gt5pct", "improved", "worsened", "unchanged",
                        "mean_move_cm", "moved_at_least_1mm", "adjacent_delta_mae_cm", "ownership_accuracy")
                frame_rows.append(dict(frame=frame, mode=mode, area=area, pixels=subset[0]["pixels"],
                                       **{k: mean(np.array([r[k] for r in subset if r[k] is not None]))
                                          for k in cols}))
    write_csv(out / "metrics_frame_seed.csv", rows)
    write_csv(out / "metrics_frame_seed_mean.csv", frame_rows)
    summary = {}
    for mode in ("raw", *MODES):
        summary[mode] = {}
        for area in dict.fromkeys(r["area"] for r in frame_rows):
            subset = [r for r in frame_rows if r["mode"] == mode and r["area"] == area]
            summary[mode][area] = {key: mean(np.array([r[key] for r in subset if r[key] is not None]))
                                   for key in cols}
            summary[mode][area]["frames_with_pixels"] = sum(r["pixels"] > 0 for r in subset)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--yellow-only", action="store_true", help="Run C002a on the C002 yellow mask")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "results/C002a-cnn-yellow-mask-001" if args.yellow_only else C002
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    c001 = json.loads((C001 / "manifest.json").read_text())
    assert sha(SOURCE) == c001["prediction_sha256"]
    with np.load(SOURCE) as cache, np.load(C001 / "evaluation_arrays.npz") as evaluation:
        rgb, original, confidence, intrinsics, extrinsics = (
            cache[k][1:] for k in ("rgb", "depth", "confidence", "intrinsics", "extrinsics")
        )
        gt, raw, valid, edge = (
            evaluation[k][1:] for k in ("camera_z_gt_m", "camera_z_pred_m", "valid", "gt_boundary")
        )
        bins = np.stack([evaluation[f"f{f:02d}_confidence_bin"] for f in FRAMES])
        soft = np.stack([evaluation[f"f{f:02d}_soft_rgb_roi"] for f in FRAMES])
    scale = c001["gt_scale"]
    assert np.array_equal(raw, original * scale)
    args.out.mkdir(parents=True, exist_ok=False)
    q = np.stack([np.searchsorted(np.sort(c.ravel()), c, side="right") / c.size for c in confidence])
    normalized = np.log(original / np.median(original, axis=(1, 2), keepdims=True))
    features = np.concatenate((rgb / 255.0, normalized[..., None], q[..., None]), axis=-1)
    features = torch.as_tensor(features, dtype=torch.float32, device=device)
    zero_confidence = features.clone()
    zero_confidence[..., 4] = 0
    features_by_mode = dict(zip(MODES, (zero_confidence, features)))
    target = torch.from_numpy(np.log(np.where(valid, gt, raw) / raw)).to(device)
    weights = torch.from_numpy((valid * (1.0 + edge)).astype(np.float32)).to(device)
    shape = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    selected_frames = []
    for frame, z in zip(FRAMES, original):
        local_range = cv2.dilate(z, shape, borderType=cv2.BORDER_REPLICATE) - cv2.erode(
            z, shape, borderType=cv2.BORDER_REPLICATE
        )
        selected = local_range / np.maximum(z, 1e-6) > 0.03
        if args.yellow_only:
            with np.load(C002 / f"frame_{frame:02d}/reference.npz") as reference:
                assert np.array_equal(selected, reference["selected_5x5"])
                assert np.array_equal(z * scale, reference["raw_depth_m"])
        selected_frames.append(selected)
    selected_tensor = torch.as_tensor(np.stack(selected_frames), device=device) if args.yellow_only else None
    rows = []
    for i, frame in enumerate(FRAMES):
        folder = args.out / f"frame_{frame:02d}"
        folder.mkdir()
        selected = selected_frames[i]
        areas = dict(all=valid[i], boundary=edge[i], interior=~edge[i],
                     low_confidence=bins[i] == 0, soft_interior=soft[i] & ~edge[i],
                     selected=selected, outside_selected=~selected)
        evaluate(rows, frame, None, "raw", raw[i], raw[i], gt[i], valid[i], areas)
        np.savez_compressed(folder / "reference.npz", raw_depth_m=raw[i], gt_m=gt[i],
                            confidence=confidence[i], confidence_percentile=q[i],
                            valid=valid[i], gt_boundary=edge[i], selected_5x5=selected,
                            soft_rgb_roi=soft[i], confidence_bin=bins[i])
        export_ply(folder, "raw", raw[i], rgb[i], intrinsics[i], extrinsics[i], scale,
                   selected, np.zeros_like(selected))
        representative = []
        for seed in SEEDS:
            patches = schedule(edge, valid, i, seed)
            if args.yellow_only:
                previous = np.load(C002 / f"frame_{frame:02d}/seed_{seed}/patch_schedule.npy")
                assert np.array_equal(patches, previous)
            seed_dir = folder / f"seed_{seed}"
            seed_dir.mkdir()
            np.save(seed_dir / "patch_schedule.npy", patches)
            for mode in MODES:
                x = features_by_mode[mode]
                model, optimizer, log = train(x, target, weights, patches, seed, device, selected_tensor)
                with torch.inference_mode():
                    residual = model(x[i:i+1].permute(0, 3, 1, 2))[0].cpu().numpy()
                if args.yellow_only:
                    residual[~selected] = 0.0
                    pred = raw[i].copy()
                    pred[selected] = raw[i][selected] * np.exp(residual[selected])
                    assert np.array_equal(pred[~selected], raw[i][~selected])
                else:
                    pred = raw[i] * np.exp(residual)
                assert np.isfinite(pred).all() and (pred > 0).all()
                torch.save(dict(model=model.cpu().state_dict(), optimizer=optimizer.state_dict(),
                                steps=STEPS, mode=mode, frame=frame, seed=seed), seed_dir / f"{mode}.pt")
                (seed_dir / f"{mode}_train.json").write_text(json.dumps(log, indent=2) + "\n")
                changed = np.abs(pred - raw[i]) >= 0.001
                np.savez_compressed(seed_dir / f"{mode}.npz", refined_depth_m=pred, log_residual=residual,
                                    abs_error_change_m=np.abs(pred - gt[i]) - np.abs(raw[i] - gt[i]),
                                    changed_1mm=changed)
                evaluate(rows, frame, seed, mode, pred, raw[i], gt[i], valid[i], areas)
                if seed == SEEDS[0]:
                    representative.append(pred)
                    export_ply(folder, mode, pred, rgb[i], intrinsics[i], extrinsics[i], scale,
                               selected, changed)
                print(f"frame={frame} seed={seed} {mode} finished", flush=True)
        figure(folder, rgb[i], gt[i], valid[i], (raw[i], *representative))
    summarize(args.out, rows)
    manifest = dict(code="C002a" if args.yellow_only else "C002", status="completed",
                    correction_mask="C002 selected_5x5" if args.yellow_only else "all pixels",
                    depth_loss_mask="valid and selected" if args.yellow_only else "valid",
                    gradient_loss_mask="valid endpoints and at least one selected" if args.yellow_only else "valid endpoints",
                    paired_baseline_manifest_sha256=sha(C002 / "manifest.json") if args.yellow_only else None,
                    status_scope="same scene, held-out frame", scene="ai_001_001", steps=STEPS, patch_size=PATCH,
                    loss_margin=MARGIN, width=WIDTH, log_depth_limit=LIMIT, seeds=SEEDS, modes=MODES,
                    device=args.device, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                    pytorch=torch.__version__, depth_scale=scale, gradient_weight=0.25,
                    checkpoint_steps=STEPS, learning_rate=0.001, weight_decay=0.0001,
                    evaluation_frames=FRAMES, calibration_frame=0, evaluation_folds={
                        str(frame): [f for f in FRAMES if f != frame] for frame in FRAMES
                    }, prediction_sha256=sha(SOURCE), c001_manifest_sha256=sha(C001 / "manifest.json"),
                    evaluation_arrays_sha256=sha(C001 / "evaluation_arrays.npz"),
                    script_sha256=sha(Path(__file__)), plan_sha256=sha(PLAN),
                    ply_units="VGGT predicted world frame, relative scale",
                    patch_schedule_frame_indices=dict(enumerate(FRAMES)))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
