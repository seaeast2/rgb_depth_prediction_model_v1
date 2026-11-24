"""C002c: raster-order midpoint updates towards the closest RGB neighbor."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from C002_cnn_confidence import FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv

REFERENCE = ROOT / "results/C002a-cnn-yellow-mask-001"
MAX_PASSES = 30
TOL_M = 0.001
PLY_PASSES = (0, 1, 2, 5, 10, 20, 30)


def choose_neighbors(rgb, selected):
    """Return raster-sorted target and neighbor indices, with raster-order ties."""
    h, w = selected.shape
    target = np.flatnonzero(selected)
    y, x = np.divmod(target, w)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    dy, dx = np.array(offsets).T
    yy, xx = y[:, None] + dy, x[:, None] + dx
    inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    yy, xx = yy.clip(0, h - 1), xx.clip(0, w - 1)
    colors = rgb.astype(np.int32)
    differences = colors[yy, xx] - colors[y, x][:, None, :]
    squared_rgb = np.where(inside, np.square(differences).sum(axis=-1), np.inf)
    pick = squared_rgb.argmin(axis=1)
    row = np.arange(len(y))
    neighbor = yy[row, pick] * w + xx[row, pick]
    assert (neighbor != target).all()
    return target, neighbor, squared_rgb[row, pick]


def iterate(raw, target, neighbor):
    current = raw.copy().ravel()
    frames = [raw.copy()]
    log = [dict(step=0, max_step_move_m=0.0, step_moved_at_least_1mm=0)]
    for step in range(1, MAX_PASSES + 1):
        before = current[target].copy()
        for pixel, anchor in zip(target, neighbor):
            current[pixel] = 0.5 * (float(current[pixel]) + float(current[anchor]))
        movement = np.abs(current[target] - before)
        log.append(dict(step=step, max_step_move_m=float(movement.max(initial=0)),
                        step_moved_at_least_1mm=int((movement >= TOL_M).sum())))
        frames.append(current.reshape(raw.shape).copy())
        if log[-1]["step_moved_at_least_1mm"] == 0:
            break
    return np.stack(frames), log


def animate(path, frame, rgb, target, depths):
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), bool)
    mask.ravel()[target] = True
    palette = plt.colormaps["coolwarm"]
    pictures = []
    for step, depth in enumerate(depths):
        shift_cm = (depth - depths[0]) * 100
        heat = np.asarray(palette((shift_cm.clip(-10, 10) + 10) / 20, bytes=True))[..., :3]
        panel = rgb.copy()
        panel[mask] = heat[mask]
        canvas = Image.new("RGB", (w, h + 42), "white")
        canvas.paste(Image.fromarray(panel), (0, 42))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 4), f"Frame {frame} | pass {step} / {len(depths)-1}", fill="black")
        draw.text((6, 22), "Blue: closer   White: unchanged   Red: farther   Range: +/-10 cm", fill="black")
        pictures.append(canvas)
    durations = [400] * len(pictures)
    durations[0], durations[-1] = 900, 1600
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=durations,
                     loop=0, disposal=2)


def plot_history(path, by_frame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for frame, rows in by_frame.items():
        passes = [row["step"] for row in rows]
        axes[0].plot(passes, [row["boundary_mae_cm"] for row in rows], label=f"Frame {frame}")
        axes[1].plot(passes, [row["step_moved_at_least_1mm"] for row in rows], label=f"Frame {frame}")
    axes[0].set(xlabel="Pass", ylabel="GT boundary MAE (cm)")
    axes[1].set(xlabel="Pass", ylabel="Pixels moved >= 1 mm in this pass")
    axes[1].set_xlim(left=1)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/C002c-scanline-rgb-midpoint-001")
    out = parser.parse_args().out
    source_manifest = REFERENCE / "manifest.json"
    provenance = json.loads(source_manifest.read_text())
    assert sha(SOURCE) == provenance["prediction_sha256"]
    scale = provenance["depth_scale"]
    with np.load(SOURCE) as source:
        rgb, k, ext, original = (source[key][1:] for key in ("rgb", "intrinsics", "extrinsics", "depth"))
    out.mkdir(parents=True, exist_ok=False)
    metrics, by_frame, info = [], {}, {}
    for index, frame in enumerate(FRAMES):
        reference = REFERENCE / f"frame_{frame:02d}/reference.npz"
        with np.load(reference) as data:
            raw, gt, valid, boundary, selected = (
                data[key] for key in ("raw_depth_m", "gt_m", "valid", "gt_boundary", "selected_5x5")
            )
        assert np.array_equal(raw, original[index] * scale)
        target, neighbor, color_distance_sq = choose_neighbors(rgb[index], selected)
        depths, history = iterate(raw, target, neighbor)
        assert np.array_equal(depths[:, ~selected], np.broadcast_to(raw[~selected],
                              (len(depths), int((~selected).sum()))))
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        areas = dict(all=valid, boundary=boundary, selected=selected, outside_selected=~selected)
        # Track excursions from the original 3x3 support while preserving the exact midpoint.
        padded = np.pad(raw, 1, mode="edge")
        raw_neighbors = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))[selected]
        lo, hi = raw_neighbors.min(axis=(1, 2)), raw_neighbors.max(axis=(1, 2))
        last = len(depths) - 1
        saved = sorted(({s for s in PLY_PASSES if s <= last} | {last}))
        for step, depth in enumerate(depths):
            shift = depth - raw
            evaluate(metrics, frame, None, step, depth, raw, gt, valid, areas)
            boundary_row = next(r for r in reversed(metrics) if r["area"] == "boundary")
            values = depth[selected]
            history[step].update(boundary_mae_cm=boundary_row["mae_cm"],
                                 pull=int((shift <= -TOL_M).sum()), push=int((shift >= TOL_M).sum()),
                                 outside_original_3x3=int(((values < lo - TOL_M) |
                                                           (values > hi + TOL_M)).sum()))
            if step in saved:
                export_ply(folder, f"pass_{step:02d}", depth, rgb[index], k[index], ext[index],
                           scale, selected, np.abs(shift) >= TOL_M)
        np.savez_compressed(folder / "depths.npz", passes_depth_m=depths, gt_m=gt, selected=selected,
                            valid=valid, gt_boundary=boundary, target_flat=target,
                            neighbor_flat=neighbor, neighbor_rgb_distance_sq=color_distance_sq)
        animate(folder / "movement.gif", frame, rgb[index], target, depths)
        write_csv(folder / "passes.csv", history)
        by_frame[frame] = history
        info[str(frame)] = dict(candidates=len(target), final_pass=last, saved_ply_passes=saved,
                                stopped_under_1mm=history[-1]["step_moved_at_least_1mm"] == 0,
                                reference_sha256=sha(reference))
        print(frame, info[str(frame)], flush=True)
    write_csv(out / "metrics_frames.csv", metrics)
    plot_history(out / "pass_history.png", by_frame)
    (out / "manifest.json").write_text(json.dumps(dict(
        code="C002c", status="completed", scene=provenance["scene"], scale=scale,
        mask="C002a 5x5 relative range > 3%", direction_rule="closest original RGB in 8 neighbors",
        distance="squared Euclidean RGB; raster-order tie", update="current-Z midpoint, in place",
        scanline="left to right, top to bottom", static_original_window_clamp=False,
        stop_tol_m=TOL_M, max_passes=MAX_PASSES, frames=info,
        input_manifest_sha256=sha(source_manifest), script_sha256=sha(Path(__file__))),
        indent=2) + "\n")


if __name__ == "__main__":
    main()
