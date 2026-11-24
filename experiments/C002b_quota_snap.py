"""Apply a 70/30 camera-direction quota to the fixed C002a candidate mask."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from C002_cnn_confidence import (
    FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv,
)


INPUT = ROOT / "results/C002a-cnn-yellow-mask-001"
TOLERANCE_M = 0.001
MAX_PASSES = 10
PULL_FRACTION = 0.7


def neighbors(depth, ys, xs, width):
    radius = width // 2
    h, w = depth.shape
    offsets = [(dy, dx) for dy in range(-radius, radius + 1)
               for dx in range(-radius, radius + 1) if (dy, dx) != (0, 0)]
    dy, dx = np.array(offsets).T
    iy, ix = ys[:, None] + dy, xs[:, None] + dx
    inside = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    iy, ix = np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)
    return iy, ix, depth[iy, ix], inside


def assign(centers, frame_mean, support):
    can_pull, can_push = support[:, 0], support[:, 1]
    pull = can_pull & ~can_push
    push = can_push & ~can_pull
    flexible = np.flatnonzero(can_pull & can_push)
    # Stable nearest-first order relative to the mean of the entire raw frame.
    order = flexible[np.argsort(centers[flexible] - frame_mean, kind="stable")]
    feasible = int((can_pull | can_push).sum())
    goal = int(np.floor(PULL_FRACTION * feasible + 0.5))
    flex_pulls = int(np.clip(goal - pull.sum(), 0, len(order)))
    pull[order[:flex_pulls]] = True
    push[order[flex_pulls:]] = True
    return np.where(pull, -1, np.where(push, 1, 0)), goal


def snap(raw, selected):
    ys, xs = np.nonzero(selected)
    center = raw[ys, xs]
    frame_mean = float(np.mean(raw, dtype=np.float64))
    windows = {width: neighbors(raw, ys, xs, width) for width in (3, 5)}
    # A direction is eligible when at least two distinct raster neighbors
    # support that side by at least 1 mm in the evaluation scale.
    widths = np.zeros((len(center), 2), np.int8)
    sides = np.array([-1, 1])
    for width, (_, _, original, inside) in windows.items():
        for j, sign in enumerate(sides):
            count = (inside & ((original - center[:, None]) * sign >= TOLERANCE_M)).sum(1)
            widths[(widths[:, j] == 0) & (count >= 2), j] = width
    direction, goal = assign(center, frame_mean, widths > 0)
    used_width = np.where(direction < 0, widths[:, 0], np.where(direction > 0, widths[:, 1], 0))
    groups = []
    for width, (iy, ix, original, inside) in windows.items():
        use = used_width == width
        if not use.any():
            continue
        old = original[use]
        sign = direction[use, None]
        start = center[use, None]
        member = inside[use] & ((old - start) * sign >= TOLERANCE_M)
        # Keep the assigned side and the original local range for every pass.
        lo, hi = np.minimum(old.min(1), start[:, 0]), np.maximum(old.max(1), start[:, 0])
        groups.append((use, iy[use], ix[use], old, sign, start, member, lo, hi))
    current = raw.copy()
    history = []
    first = None
    for step in range(1, MAX_PASSES + 1):
        target = center.copy()
        for use, iy, ix, old, sign, start, member, lo, hi in groups:
            updated = current[iy, ix]
            still_supports = ((updated - start) * sign >= TOLERANCE_M) & (
                (updated >= lo[:, None]) & (updated <= hi[:, None]))
            supported_depth = np.where(still_supports, updated, old)
            candidate = np.nanmedian(np.where(member, supported_depth, np.nan), axis=1)
            target[use] = np.clip(candidate, lo, hi)
        delta = np.abs(target - current[ys, xs])
        current[ys, xs] = target
        if step == 1:
            first = current.copy()
        history.append(dict(step=step, max_update_m=float(delta.max(initial=0)),
                            changes_at_least_1mm=int((delta >= TOLERANCE_M).sum())))
        if not (delta >= TOLERANCE_M).any():
            break
    for result in (first, current):
        assert np.array_equal(result[~selected], raw[~selected])
        shift = result[ys, xs] - center
        assert np.array_equal(np.sign(shift), direction)
        for use, _, _, _, _, _, _, lo, hi in groups:
            assert ((result[ys[use], xs[use]] >= lo) & (result[ys[use], xs[use]] <= hi)).all()
    direction_map = np.zeros(raw.shape, np.int8)
    window_map = np.zeros(raw.shape, np.int8)
    direction_map[ys, xs] = direction
    window_map[ys, xs] = used_width
    counts = dict(mean_raw_z_m=frame_mean, selected=int(selected.sum()), pull=int((direction < 0).sum()),
                  push=int((direction > 0).sum()), no_support=int((direction == 0).sum()),
                  requested_pull_count=goal, pull_only=int(((widths[:, 0] > 0) & (widths[:, 1] == 0)).sum()),
                  push_only=int(((widths[:, 1] > 0) & (widths[:, 0] == 0)).sum()),
                  window_3=int((used_width == 3).sum()), window_5=int((used_width == 5).sum()),
                  converged_under_1mm=history[-1]["changes_at_least_1mm"] == 0,
                  history=history)
    return first, current, direction_map, window_map, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/C002b-depth-quota-001")
    out = parser.parse_args().out
    source_manifest = INPUT / "manifest.json"
    source = json.loads(source_manifest.read_text())
    assert source["prediction_sha256"] == sha(SOURCE)
    scale = source["depth_scale"]
    with np.load(SOURCE) as data:
        rgb, k, ext = (data[key][1:] for key in ("rgb", "intrinsics", "extrinsics"))
    out.mkdir(parents=True, exist_ok=False)
    rows, counts = [], {}
    modes = ("raw", "one_pass", "iterated")
    for i, frame in enumerate(FRAMES):
        reference = INPUT / f"frame_{frame:02d}/reference.npz"
        with np.load(reference) as data:
            raw, gt, valid, edge, selected = (
                data[key] for key in ("raw_depth_m", "gt_m", "valid", "gt_boundary", "selected_5x5")
            )
        first, refined, direction, window, info = snap(raw, selected)
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        info["reference_sha256"] = sha(reference)
        counts[str(frame)] = info
        areas = dict(all=valid, boundary=edge, selected=selected, outside_selected=~selected,
                     pull=direction == -1, push=direction == 1)
        for mode, depth in zip(modes, (raw, first, refined)):
            evaluate(rows, frame, None, mode, depth, raw, gt, valid, areas)
            export_ply(folder, mode, depth, rgb[i], k[i], ext[i], scale, selected,
                       np.abs(depth - raw) >= TOLERANCE_M)
        np.savez_compressed(folder / "depths.npz", original_m=raw, one_pass_m=first,
                            iterated_m=refined, direction=direction, selected=selected,
                            window_size=window, valid=valid, gt_m=gt)
        h, w = raw.shape
        canvas = Image.new("RGB", (2 * w, h + 24), "white")
        direction_rgb = rgb[i].copy()
        direction_rgb[selected & (direction == 0)] = (255, 220, 0)
        direction_rgb[direction < 0] = (255, 42, 42)
        direction_rgb[direction > 0] = (0, 195, 255)
        canvas.paste(Image.fromarray(rgb[i]), (0, 24))
        canvas.paste(Image.fromarray(direction_rgb), (w, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 5), f"Frame {frame} | RGB", fill="black")
        draw.text((w + 5, 5), "Red: pull  |  Blue: push  |  Yellow: no support", fill="black")
        canvas.save(folder / "directions.png")
        print(frame, {key: info[key] for key in ("selected", "pull", "push", "no_support",
                                                "requested_pull_count", "converged_under_1mm")}, flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    summary = {}
    for mode in modes:
        summary[mode] = {area: float(np.mean([r["mae_cm"] for r in rows
                                              if r["mode"] == mode and r["area"] == area]))
                         for area in ("all", "boundary", "selected", "pull", "push")}
    (out / "manifest.json").write_text(json.dumps(dict(
        code="C002b", scene=source["scene"], evaluation_frames=list(FRAMES), evaluation_scale=scale,
        source_manifest_sha256=sha(source_manifest), script_sha256=sha(Path(__file__)),
        pull_fraction=PULL_FRACTION, tol_m=TOLERANCE_M, max_passes=MAX_PASSES,
        order="near-to-far by raw pixel Z minus the whole-frame raw Z mean, after one-sided assignments",
        candidate="median of >= 2 same-side neighbors supporting >= 1 mm movement; 3x3 before 5x5",
        frames=counts, mae_cm_equal_frame_mean=summary), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
