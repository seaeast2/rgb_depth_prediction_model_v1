"""Test confidence thresholds on frozen D002/D003 proposals without retraining."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from C002_cnn_confidence import FRAMES, ROOT, evaluate, export_ply, sha, write_csv
from D001_anchor_direction_oracle import BASE, MOVE_THRESHOLD_M
from D002_anchor_direction_tree import D001, load_inputs

D002 = ROOT / "results/D002-anchor-direction-tree-001"
D003 = ROOT / "results/D003-anchor-direction-svm-001"
QUANTILES = (0.20, 0.10, 0.05)


def sloped_surface_proxy(gt, valid, boundary):
    """Find steep, locally planar camera-Z regions using GT for evaluation only."""
    z = np.where(valid, gt, 1).astype(np.float64)
    inv = 1 / z
    kernel = np.ones((5, 5), np.uint8)
    all_valid = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                          borderValue=0).astype(bool)
    amean = cv2.blur(inv, (5, 5))
    square_mean = cv2.blur(inv ** 2, (5, 5))
    coords = np.arange(-2, 3, dtype=np.float64)
    # For an ideal 3D plane, inverse camera Z is affine in image coordinates.
    ax = cv2.filter2D(inv, -1, np.tile(coords, (5, 1)) / 50)
    ay = cv2.filter2D(inv, -1, np.tile(coords[:, None], (1, 5)) / 50)
    residual = np.sqrt(np.maximum(square_mean - amean ** 2 - 2 * (ax ** 2 + ay ** 2), 0)) / amean
    hi = cv2.dilate(z.astype(np.float32), kernel)
    lo = cv2.erode(z.astype(np.float32), kernel)
    return all_valid & ~boundary & ((hi - lo) / z > 0.03) & (residual <= 0.002)


def draw_mask(path, rgb, orphan, cutoffs, confidence):
    h, w = rgb.shape[:2]
    panel = Image.new("RGB", (w * 4, h + 24), "white")
    panel.paste(Image.fromarray(rgb), (0, 24))
    draw = ImageDraw.Draw(panel)
    draw.text((5, 5), "RGB | blue: blocked, orange: eligible", fill="black")
    for i, (name, limit) in enumerate(cutoffs.items(), start=1):
        colors = rgb.copy()
        colors[orphan & (confidence > limit)] = (57, 151, 255)
        colors[orphan & (confidence <= limit)] = (255, 150, 25)
        panel.paste(Image.fromarray(colors), (w * i, 24))
        draw.text((w * i + 5, 5), f"Confidence {name}", fill="black")
    panel.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D004-confidence-gate-001")
    out = parser.parse_args().out
    metadata = json.loads((D001 / "manifest.json").read_text())
    (rgbs, intrinsics, extrinsics, _, confidences), source = load_inputs(metadata)
    out.mkdir(parents=True, exist_ok=False)
    rows, gates, input_hashes = [], [], {}
    modes = ("baseline", "tree", "linear", "rbf")
    for i, frame in enumerate(FRAMES):
        name = f"frame_{frame:02d}"
        prior = BASE / name / "depths.npz"
        with np.load(prior) as d:
            baseline = d["passes_depth_m"][-1]
            gt, valid, edge, selected, supported = (
                d[k] for k in ("gt_m", "valid", "gt_boundary", "selected", "supported")
            )
        orphan = selected & ~supported
        paths = dict(tree=D002 / name / "predictions.npz", linear=D003 / name / "linear.npz",
                     rbf=D003 / name / "rbf.npz")
        depths = {"baseline": baseline}
        for model, path in paths.items():
            with np.load(path) as d:
                assert np.array_equal(orphan, d["orphan"])
                depths[model] = d["depth_m"]
        input_hashes[str(frame)] = {k: sha(v) for k, v in {"baseline": prior, **paths}.items()}
        confidence = confidences[i]
        cutoffs = {f"bottom{int(100*q):02d}": float(np.quantile(confidence, q)) for q in QUANTILES}
        proxy = sloped_surface_proxy(gt, valid, edge)
        areas = dict(all=valid, boundary=edge, orphan=orphan, orphan_boundary=orphan & edge,
                     orphan_interior=orphan & ~edge, orphan_sloped_planar=orphan & proxy)
        folder = out / name
        folder.mkdir()
        draw_mask(folder / "confidence_gate.png", rgbs[i], orphan, cutoffs, confidence)
        saved_arrays = dict(confidence=confidence, orphan=orphan, selected_5x5=selected,
                            gt_boundary=edge, gt_sloped_planar_proxy=proxy, baseline_m=baseline)
        error_before = np.abs(baseline - gt)
        for model in modes:
            original = depths[model]
            evaluate(rows, frame, None, model, original, baseline, gt, valid, areas)
            if model == "baseline":
                continue
            original_moved = np.abs(original - baseline) >= MOVE_THRESHOLD_M
            error_change = np.abs(original - gt) - error_before
            for tag, threshold in cutoffs.items():
                eligible = orphan & (confidence <= threshold)
                guarded = np.where(eligible, original, baseline)
                assert np.array_equal(guarded[~eligible], baseline[~eligible])
                label = f"{model}_{tag}"
                moved = np.abs(guarded - baseline) >= MOVE_THRESHOLD_M
                evaluate(rows, frame, None, label, guarded, baseline, gt, valid, areas)
                blocked = original_moved & ~eligible & valid
                for area, area_mask in areas.items():
                    mask = area_mask & valid
                    denied = blocked & mask
                    gates.append(dict(frame=frame, model=model, gate=tag, confidence_cut=threshold,
                                      area=area, pixels=int(mask.sum()), eligible=int((eligible & mask).sum()),
                                      native_moved=int((original_moved & mask).sum()),
                                      still_moved=int((moved & mask).sum()), blocked=int(denied.sum()),
                                      blocked_would_worsen=int((denied & (error_change > 1e-6)).sum()),
                                      blocked_would_improve=int((denied & (error_change < -1e-6)).sum())))
                export_ply(folder, label, guarded, rgbs[i], intrinsics[i], extrinsics[i], metadata["scale"],
                           orphan, moved)
                saved_arrays[f"{label}_depth_m"] = guarded
        np.savez_compressed(folder / "gated_depths.npz", **saved_arrays)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "gate_counts.csv", gates)
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        summary[mode] = {}
        for area in areas:
            values = [r["mae_cm"] for r in rows if r["mode"] == mode and r["area"] == area
                      and r["mae_cm"] is not None]
            summary[mode][area] = float(np.mean(values)) if values else None
    (out / "manifest.json").write_text(json.dumps(dict(
        code="D004", status="completed", scene=metadata["scene"], confidence_quantiles=QUANTILES,
        gate="only frozen D001 targets at or below whole-frame raw confidence quantile may move",
        baseline="C002d final depths; all prior C002d moves fixed",
        proxy="GT-only diagnostic: valid 5x5, outside GT edge band, depth range >3%, inverse-Z plane RMS <0.2%",
        summary_equal_frame_mean_mae_cm=summary, source_inputs=source, frames_input_hashes=input_hashes,
        script_sha256=sha(Path(__file__))), indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
