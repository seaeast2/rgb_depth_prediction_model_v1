"""Evaluate cached VGGT-Omega depth against Hypersim GT for C001."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from B003_B004_fair_compare import edge_mask

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/B001-inputs-001"
SCENE = "ai_001_001"
# Pixel coordinates (x, y) selected from the aligned RGB montage before
# examining C001 depth errors, GT, or confidence. No obvious soft contour in 30.
ROIS = {
    10: {
        "soft": [[390, 47], [469, 54], [446, 158], [367, 149]],
        "sharp": [[218, 94], [303, 105], [297, 131], [213, 121]],
        "profile": [379, 451, 116],
    },
    20: {
        "soft": [[486, 38], [509, 38], [509, 144], [466, 142]],
        "sharp": [[63, 100], [164, 99], [161, 135], [67, 145]],
        "profile": [480, 507, 107],
    },
    30: {
        "soft": [],
        "sharp": [[404, 57], [495, 63], [496, 112], [405, 99]],
        "profile": None,
    },
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raster_polygon(shape, vertices):
    mask = np.zeros(shape, np.uint8)
    if vertices:
        cv2.fillPoly(mask, [np.asarray(vertices, np.int32)], 1)
    return mask.astype(bool)


def mean(values):
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def pair_errors(pred, gt, mask):
    errors = []
    for axis in (0, 1):
        a, b = (mask[:-1], mask[1:]) if axis == 0 else (mask[:, :-1], mask[:, 1:])
        errors.append(np.abs(np.diff(pred, axis=axis) - np.diff(gt, axis=axis))[a & b])
    return np.concatenate(errors)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_diagnostic(path, frame, rgb, rank, edge, valid, error, roi):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title(f"Frame {frame} | RGB ROIs")
    for name, color in (("soft", "yellow"), ("sharp", "cyan")):
        if roi[name]:
            points = np.asarray(roi[name] + roi[name][:1])
            axes[0].plot(points[:, 0], points[:, 1], color=color, lw=1.2, label=name)
    axes[0].legend(loc="lower left", fontsize=8)
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("#707070")
    im = axes[1].imshow(np.ma.masked_where(~valid, rank), vmin=0, vmax=1, cmap=cmap)
    axes[1].set_title("Confidence percentile")
    fig.colorbar(im, ax=axes[1], shrink=0.72)
    cmap = plt.colormaps["magma"].copy()
    cmap.set_bad("#707070")
    im = axes[2].imshow(np.ma.masked_where(~valid, error * 100), vmin=0, vmax=25, cmap=cmap)
    axes[2].contour(edge, levels=[0.5], colors=["cyan"], linewidths=0.30)
    axes[2].set_title("Absolute Z error + GT edge band")
    fig.colorbar(im, ax=axes[2], shrink=0.72, label="cm (clipped at 25)")
    for axis in axes:
        axis.axis("off")
    fig.savefig(path, dpi=115)
    plt.close(fig)


def draw_profiles(path, profiles):
    fig, axes = plt.subplots(len(profiles), 2, figsize=(10, 3 * len(profiles)),
                             squeeze=False, constrained_layout=True)
    for (frame, y, x, pred, gt), (left, right) in zip(profiles, axes):
        left.plot(x, gt, label="GT")
        left.plot(x, pred, label="VGGT-Omega")
        left.legend()
        left.set(title=f"Frame {frame}, row {y}", ylabel="Camera Z (m)", xlabel="Pixel x")
        right.plot(x[1:], np.diff(pred) * 100, label="VGGT-Omega")
        right.plot(x[1:], np.diff(gt) * 100, label="GT")
        right.legend()
        right.set(title="Adjacent depth change", ylabel="Delta Z (cm)", xlabel="Pixel x")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/C001-confidence-error-001")
    out = parser.parse_args().out
    source = INPUT / SCENE
    scene_manifest = source / "manifest.json"
    metadata = json.loads(scene_manifest.read_text())
    records = metadata["frames"]
    assert [r["frame"] for r in records] == [0, 10, 20, 30]
    cache = source / "predictions.npz"
    with np.load(cache) as data:
        rgb, raw, confidence, intrinsics, extrinsics = (
            data[key] for key in ("rgb", "depth", "confidence", "intrinsics", "extrinsics")
        )
    h, w = raw.shape[1:]
    assert raw.shape == confidence.shape == (4, 384, 512)
    assert np.isfinite(raw).all() and (raw > 0).all() and np.isfinite(confidence).all()
    gt_frames = []
    source_hashes = {}
    input_shapes = []
    for record, cached_rgb in zip(records, rgb):
        files = {key: INPUT / "data" / record[key]["path"] for key in ("rgb", "depth")}
        for key, path in files.items():
            digest = sha(path)
            assert digest == record[key]["sha256"], path
            source_hashes[str(path.relative_to(ROOT))] = digest
        image = cv2.cvtColor(cv2.imread(str(files["rgb"])), cv2.COLOR_BGR2RGB)
        with np.load(files["depth"]) as data:
            gt = np.squeeze(data["data"]).astype(np.float32)
        assert gt.shape == image.shape[:2]
        aligned = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        assert np.array_equal(aligned, cached_rgb), files["rgb"]
        input_shapes.append(list(gt.shape))
        # Match B001's nearest-neighbor sampling convention.
        gt_frames.append(cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST))
    gt = np.stack(gt_frames)
    valid = np.isfinite(gt) & (gt >= 0.1) & (gt <= 80)
    edge = np.stack([edge_mask(z, mask) for z, mask in zip(gt, valid)])
    calibration = valid[0] & ~edge[0]
    scale = float(np.median(gt[0][calibration] / raw[0][calibration]))
    predicted = raw * scale
    error = np.abs(predicted - gt)
    out.mkdir(parents=True, exist_ok=False)
    rows, profiles = [], []
    npz = dict(frames=np.array([0, 10, 20, 30]), valid=valid, gt_boundary=edge,
               camera_z_gt_m=gt, camera_z_pred_m=predicted, abs_error_m=error,
               confidence=confidence, intrinsics=intrinsics, extrinsics=extrinsics)
    for i, frame in enumerate((10, 20, 30), start=1):
        roi = ROIS[frame]
        soft = raster_polygon((h, w), roi["soft"])
        sharp = raster_polygon((h, w), roi["sharp"])
        # Rank valid GT pixels within the frame once and reuse the split for all ROIs.
        vals = confidence[i][valid[i]]
        lo, hi = np.quantile(vals, [0.2, 0.8])
        bins = np.full((h, w), -1, np.int8)
        bins[valid[i]] = 1
        bins[valid[i] & (confidence[i] <= lo)] = 0
        bins[valid[i] & (confidence[i] > hi)] = 2
        rank = np.searchsorted(np.sort(vals), confidence[i], side="right") / len(vals)
        areas = {"all": valid[i], "boundary": edge[i], "interior": ~edge[i],
                 "soft_interior": soft & ~edge[i], "sharp_interior": sharp & ~edge[i]}
        npz.update({f"f{frame:02d}_soft_rgb_roi": soft, f"f{frame:02d}_sharp_rgb_roi": sharp,
                    f"f{frame:02d}_confidence_bin": bins})
        for area, area_mask in areas.items():
            for code, label in enumerate(("low20", "mid60", "high20", "all")):
                mask = valid[i] & area_mask
                if code < 3:
                    mask &= bins == code
                err = error[i][mask] * 100
                pairs = pair_errors(predicted[i], gt[i], mask) * 100
                rows.append(dict(frame=frame, area=area, confidence_bin=label, pixels=int(mask.sum()),
                                 mae_cm=mean(err), p90_cm=float(np.quantile(err, 0.9)) if err.size else None,
                                 relative_error_gt5pct=mean(error[i][mask] > 0.05 * gt[i][mask]),
                                 adjacent_pairs=int(pairs.size), adjacent_delta_mae_cm=mean(pairs),
                                 confidence_p20=float(lo), confidence_p80=float(hi)))
        if roi["profile"]:
            x0, x1, y = roi["profile"]
            x = np.arange(x0, x1 + 1)
            support = valid[i, y, x] & soft[y, x] & ~edge[i, y, x]
            profiles.append((frame, y, x, np.where(support, predicted[i, y, x], np.nan),
                             np.where(support, gt[i, y, x], np.nan)))
        draw_diagnostic(out / f"frame_{frame:02d}_diagnostic.png", frame, rgb[i], rank, edge[i],
                        valid[i], error[i], roi)
    draw_profiles(out / "soft_surface_profiles.png", profiles)
    np.savez_compressed(out / "evaluation_arrays.npz", **npz)
    write_csv(out / "metrics_frames.csv", rows)
    summary = []
    for area in areas:
        for label in ("low20", "mid60", "high20", "all"):
            group = [r for r in rows if r["area"] == area and r["confidence_bin"] == label]
            avg = {key: mean(np.array([r[key] for r in group if r[key] is not None]))
                   for key in ("mae_cm", "p90_cm", "relative_error_gt5pct", "adjacent_delta_mae_cm")}
            summary.append(dict(area=area, confidence_bin=label, frames_with_pixels=sum(r["pixels"] > 0 for r in group),
                                pixels=sum(r["pixels"] for r in group), **avg))
    write_csv(out / "metrics_equal_frame_mean.csv", summary)
    manifest = dict(code="C001", status="completed", scene=SCENE, calibrated_frame=0,
                    evaluation_frames=[10, 20, 30], gt_scale=scale, calibration_pixels=int(calibration.sum()),
                    units="optical-axis Z in meters; error metrics in centimeters",
                    original_gt_shapes=input_shapes, aligned_hw=[h, w],
                    alignment="B001 cached RGB INTER_AREA, GT INTER_NEAREST",
                    gt_valid_m=[0.1, 80], gt_boundary="B001 depth jump > 5%, 1 px dilation",
                    confidence_bins="quantiles over valid GT pixels, inclusive lower cut and strict upper cut; ties stay together",
                    roi_notes={"10": "Soft fabric/window shade interior; comparison textured wall tile",
                               "20": "Soft window shade interior; comparison textured wall tile",
                               "30": "No clear soft contour ROI selected; comparison textured wall tile",
                               "scope": "Visual softness proxy from RGB, no measured blur or paired texture control"},
                    roi_xy=ROIS, prediction_sha256=sha(cache), manifest_sha256=sha(scene_manifest),
                    source_hashes=source_hashes, checkpoint_sha256=metadata["checkpoint_sha256"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"C001 complete: {out}, scale={scale:.8f}, calibration={calibration.sum()} pixels")


if __name__ == "__main__":
    main()
