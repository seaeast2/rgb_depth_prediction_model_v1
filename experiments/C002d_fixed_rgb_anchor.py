"""Iterate towards fixed, non-candidate RGB anchors on C002a's masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from C002_cnn_confidence import FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv
from C002c_scanline_rgb_midpoint import (
    MAX_PASSES, PLY_PASSES, REFERENCE, TOL_M, animate, iterate, plot_history,
)


def find_anchors(rgb, selected):
    height, width = selected.shape
    target = np.flatnonzero(selected)
    anchors = np.full(target.shape, -1, dtype=np.int64)
    windows = np.zeros(target.shape, dtype=np.int8)
    colors = rgb.astype(np.int32)
    for size in (3, 5):
        pending = np.flatnonzero(anchors < 0)
        y, x = np.divmod(target[pending], width)
        radius = size // 2
        offsets = [(dy, dx) for dy in range(-radius, radius + 1)
                   for dx in range(-radius, radius + 1) if dy or dx]
        dy, dx = np.array(offsets).T
        iy, ix = y[:, None] + dy, x[:, None] + dx
        inside = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
        iy, ix = iy.clip(0, height - 1), ix.clip(0, width - 1)
        eligible = inside & ~selected[iy, ix]
        difference = colors[iy, ix] - colors[y, x][:, None, :]
        distance = np.where(eligible, np.square(difference).sum(axis=-1), np.inf)
        best = distance.argmin(axis=1)
        rows = np.flatnonzero(eligible.any(axis=1))
        anchors[pending[rows]] = iy[rows, best[rows]] * width + ix[rows, best[rows]]
        windows[pending[rows]] = size
    assert not selected.ravel()[anchors[anchors >= 0]].any()
    return target, anchors, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/C002d-fixed-rgb-anchor-001")
    out = parser.parse_args().out
    manifest_path = REFERENCE / "manifest.json"
    source = json.loads(manifest_path.read_text())
    assert sha(SOURCE) == source["prediction_sha256"]
    scale = source["depth_scale"]
    with np.load(SOURCE) as cache:
        rgb, k, ext, raw_relative = (
            cache[key][1:] for key in ("rgb", "intrinsics", "extrinsics", "depth")
        )

    out.mkdir(parents=True, exist_ok=False)
    rows, by_frame, frames = [], {}, {}
    for i, frame in enumerate(FRAMES):
        reference = REFERENCE / f"frame_{frame:02d}/reference.npz"
        with np.load(reference) as array:
            raw, gt, valid, boundary, selected = (
                array[key] for key in ("raw_depth_m", "gt_m", "valid", "gt_boundary", "selected_5x5")
            )
        assert np.array_equal(raw, raw_relative[i] * scale)
        target, anchors, windows = find_anchors(rgb[i], selected)
        supported = anchors >= 0
        positions, anchor_positions = target[supported], anchors[supported]
        depths, history = iterate(raw, positions, anchor_positions)
        flat = depths.reshape(len(depths), -1)
        fixed = np.ones(raw.size, bool)
        fixed[positions] = False
        assert np.array_equal(flat[:, fixed], np.broadcast_to(raw.ravel()[fixed], flat[:, fixed].shape))
        errors_to_anchor = np.abs(flat[:, positions] - raw.ravel()[anchor_positions])
        assert (np.diff(errors_to_anchor, axis=0) <= 1e-6).all()

        supported_map = (~fixed).reshape(raw.shape)
        window_map = np.zeros(raw.size, dtype=np.int8)
        window_map[target] = windows
        window_map = window_map.reshape(raw.shape)
        areas = dict(all=valid, boundary=boundary, selected=selected, outside_selected=~selected,
                     supported=supported_map, unanchored=selected & ~supported_map,
                     anchor_3x3=window_map == 3, anchor_5x5=window_map == 5)
        last = len(depths) - 1
        saved = sorted({step for step in PLY_PASSES if step <= last} | {last})
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        for step, depth in enumerate(depths):
            start = len(rows)
            evaluate(rows, frame, None, step, depth, raw, gt, valid, areas)
            values = {row["area"]: row["mae_cm"] for row in rows[start:]}
            shift = depth - raw
            history[step].update(boundary_mae_cm=values["boundary"],
                                 selected_mae_cm=values["selected"],
                                 pull=int((shift <= -TOL_M).sum()),
                                 push=int((shift >= TOL_M).sum()))
            if step in saved:
                export_ply(folder, f"pass_{step:02d}", depth, rgb[i], k[i], ext[i], scale,
                           selected, np.abs(shift) >= TOL_M)
        np.savez_compressed(folder / "depths.npz", passes_depth_m=depths, target_flat=target,
                            anchor_flat=anchors, window_size=windows, selected=selected,
                            supported=supported_map, valid=valid, gt_boundary=boundary, gt_m=gt)
        animate(folder / "movement.gif", frame, rgb[i], target, depths)
        write_csv(folder / "passes.csv", history)
        by_frame[frame] = history
        frames[str(frame)] = dict(
            selected=len(target), anchor_3x3=int((windows == 3).sum()),
            anchor_5x5=int((windows == 5).sum()), unanchored=int((~supported).sum()),
            final_pass=last, stopped_under_1mm=history[-1]["step_moved_at_least_1mm"] == 0,
            final_pull=history[-1]["pull"], final_push=history[-1]["push"],
            saved_ply_passes=saved, reference_sha256=sha(reference),
        )
        print(frame, frames[str(frame)], flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    plot_history(out / "pass_history.png", by_frame)
    summary = {}
    for label in ("raw", "one_pass", "final"):
        summary[label] = {}
        for area in ("all", "boundary", "selected", "supported"):
            by_mode = [row["mae_cm"] for row in rows if row["area"] == area
                       and row["mode"] == ({"raw": 0, "one_pass": 1}.get(label,
                                                        frames[str(row["frame"])]["final_pass"]))]
            summary[label][area] = float(np.mean(by_mode))

    (out / "manifest.json").write_text(json.dumps(dict(
        code="C002d", status="completed", scene=source["scene"], scale=scale, frames=frames,
        anchor="non-yellow in 3x3; 5x5 fallback; minimum squared RGB distance; raster ties",
        update="midpoint between current target depth and fixed original anchor depth, in raster order",
        no_support="keep original depth", max_passes=MAX_PASSES, tolerance_m=TOL_M,
        reference_manifest_sha256=sha(manifest_path), script_sha256=sha(Path(__file__)),
        iteration_code_sha256=sha(Path(__file__).with_name("C002c_scanline_rgb_midpoint.py")),
        equal_frame_mean_mae_cm=summary), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
