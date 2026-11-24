"""Propagate original RGB anchor identities into C002d's unsupported pixels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from C002_cnn_confidence import FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv
from C002c_scanline_rgb_midpoint import TOL_M, animate, iterate

BASE = ROOT / "results/C002d-fixed-rgb-anchor-001"
RGB_WEIGHT = 8.0
AMBIGUITY_COST_RATIO = 1.15
DEPTH_JUMP = 0.05


def propagation_graph(rgb, orphan, supported):
    height, width = orphan.shape
    targets = np.flatnonzero(orphan)
    y, x = np.divmod(targets, width)
    offsets = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    yy = y[:, None] + offsets[:, 0]
    xx = x[:, None] + offsets[:, 1]
    inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
    yy, xx = yy.clip(0, height - 1), xx.clip(0, width - 1)
    neighbors = yy * width + xx
    from_orphan = inside & orphan[yy, xx]
    from_supported = inside & supported[yy, xx]
    allow = from_orphan | from_supported
    source_pixels = neighbors[allow]
    destination_pixels = np.broadcast_to(targets[:, None], allow.shape)[allow]
    seeds = np.unique(neighbors[from_supported])
    graph_pixels = np.concatenate((targets, seeds))
    node = np.full(orphan.size, -1, dtype=np.int64)
    node[graph_pixels] = np.arange(graph_pixels.size)
    colors = rgb.reshape(-1, 3).astype(np.float64)
    color_diff = np.linalg.norm(colors[source_pixels] - colors[destination_pixels], axis=1)
    color_diff /= 255 * np.sqrt(3)
    steps = np.broadcast_to(np.linalg.norm(offsets, axis=1), allow.shape)[allow]
    weights = steps * (1 + RGB_WEIGHT * color_diff)
    graph = csr_matrix((weights, (node[source_pixels], node[destination_pixels])),
                       shape=(len(graph_pixels), len(graph_pixels)))

    return targets, seeds, graph


def propagation_paths(rgb, orphan, supported):
    targets, seeds, graph = propagation_graph(rgb, orphan, supported)
    costs = (dijkstra(graph, indices=np.arange(len(targets), len(targets) + len(seeds)),
                      directed=True)[:, :len(targets)]
             if seeds.size else np.empty((0, len(targets)), dtype=np.float64))
    return targets, seeds, costs


def propagate(rgb, orphan, supported, anchor_map, original):
    targets, seeds, costs = propagation_paths(rgb, orphan, supported)
    if not seeds.size:
        empty = np.full(len(targets), -1, dtype=np.int64)
        missing = np.full(len(targets), np.inf)
        return targets, empty, empty.copy(), missing, missing.copy(), np.zeros(len(targets), bool)

    column = np.arange(len(targets))
    best = costs.argmin(axis=0)
    best_cost = costs[best, column]
    seed_anchors = anchor_map[seeds]
    assert (seed_anchors >= 0).all()
    best_anchor = seed_anchors[best]
    anchor_depth = original.ravel()[seed_anchors, None]
    best_depth = original.ravel()[best_anchor][None, :]
    distinct = np.abs(anchor_depth - best_depth) > DEPTH_JUMP * np.minimum(anchor_depth, best_depth)
    alternate_cost = np.where(distinct, costs, np.inf).min(axis=0)
    reachable = np.isfinite(best_cost)
    ambiguous = reachable & (alternate_cost <= AMBIGUITY_COST_RATIO * best_cost)
    best_anchor[~reachable] = -1
    best_seed = np.where(reachable, seeds[best], -1)
    return targets, best_anchor, best_seed, best_cost, alternate_cost, ambiguous


def status_image(path, rgb, supported, accept, ambiguous, no_route):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    panel = rgb.copy()
    panel[supported] = (85, 165, 250)
    panel[accept] = (22, 205, 75)
    panel[ambiguous] = (255, 205, 0)
    panel[no_route] = (232, 47, 76)
    axes[1].imshow(panel)
    axes[1].set_title("Blue: fixed | Green: assigned | Yellow: ambiguous | Red: no path", fontsize=9)
    for axis in axes:
        axis.axis("off")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/C002e-propagated-anchor-001")
    out = parser.parse_args().out
    metadata_path = BASE / "manifest.json"
    source = json.loads(metadata_path.read_text())
    scale = source["scale"]
    with np.load(SOURCE) as cache:
        rgb, k, ext, raw_relative = (
            cache[key][1:] for key in ("rgb", "intrinsics", "extrinsics", "depth")
        )
    out.mkdir(parents=True, exist_ok=False)
    rows, overview, frames = [], [], {}
    for i, frame in enumerate(FRAMES):
        previous = BASE / f"frame_{frame:02d}/depths.npz"
        with np.load(previous) as p:
            raw, baseline = p["passes_depth_m"][[0, -1]]
            gt, valid, boundary, selected, supported, target, anchor = (
                p[name] for name in ("gt_m", "valid", "gt_boundary", "selected", "supported",
                                     "target_flat", "anchor_flat")
            )
        assert np.array_equal(raw, raw_relative[i] * scale)
        orphan = selected & ~supported
        anchor_map = np.full(raw.size, -1, np.int64)
        anchor_map[target] = anchor
        targets, anchors, seed, cost, alternate, ambiguous = propagate(
            rgb[i], orphan, supported, anchor_map, raw
        )
        accepted = (anchors >= 0) & ~ambiguous
        accepted_map = np.zeros(raw.shape, dtype=bool)
        accepted_map.ravel()[targets[accepted]] = True
        ambiguous_map = np.zeros(raw.shape, dtype=bool)
        ambiguous_map.ravel()[targets[ambiguous]] = True
        no_route = orphan & ~(accepted_map | ambiguous_map)
        depths, history = iterate(baseline, targets[accepted], anchors[accepted])
        assert np.array_equal(depths[-1][~accepted_map], baseline[~accepted_map])
        assert not selected.ravel()[anchors[accepted]].any()
        anchor_reference = raw.ravel()[anchors[accepted]]
        delta_to_anchor = np.abs(depths.reshape(len(depths), -1)[:, targets[accepted]] - anchor_reference)
        assert (np.diff(delta_to_anchor, axis=0) <= 1e-6).all()
        areas = dict(all=valid, boundary=boundary, original_candidates=selected, orphan=orphan,
                     orphan_boundary=orphan & boundary, propagated=accepted_map,
                     ambiguous=ambiguous_map, no_route=no_route)
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        for name, depth in (("raw", raw), ("C002d", baseline), ("one_pass", depths[1]), ("final", depths[-1])):
            evaluate(rows, frame, None, name, depth, baseline, gt, valid, areas)
        for step in sorted({s for s in (0, 1, 2, 5) if s < len(depths)} | {len(depths)-1}):
            depth = depths[step]
            export_ply(folder, f"pass_{step:02d}", depth, rgb[i], k[i], ext[i], scale, orphan,
                       np.abs(depth - baseline) >= TOL_M)
        np.savez_compressed(folder / "depths.npz", raw_m=raw, passes_depth_m=depths,
                            orphan=orphan, accepted=accepted_map, ambiguous=ambiguous_map,
                            no_route=no_route, target_flat=targets, anchor_flat=anchors,
                            entry_seed_flat=seed, best_cost=cost, alternate_cost=alternate,
                            valid=valid, gt_boundary=boundary, gt_m=gt)
        animate(folder / "movement.gif", frame, rgb[i], targets, depths)
        status_image(folder / "anchor_status.png", rgb[i], supported, accepted_map, ambiguous_map, no_route)
        write_csv(folder / "passes.csv", history)
        record = dict(frame=frame, orphan=int(orphan.sum()), assigned=int(accepted.sum()),
                      ambiguous=int(ambiguous.sum()), no_route=int(no_route.sum()),
                      moved_at_least_1mm=int((np.abs(depths[-1] - baseline) >= TOL_M).sum()),
                      final_pass=len(depths)-1,
                      stopped_under_1mm=history[-1]["step_moved_at_least_1mm"] == 0,
                      reference_sha256=sha(previous))
        frames[str(frame)] = record
        overview.append(record)
        print(record, flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "coverage_frames.csv", overview)
    summary = {}
    for name in ("raw", "C002d", "one_pass", "final"):
        areas = dict.fromkeys(row["area"] for row in rows)
        summary[name] = {}
        for area in areas:
            values = [row["mae_cm"] for row in rows if row["mode"] == name and row["area"] == area
                      and row["mae_cm"] is not None]
            summary[name][area] = float(np.mean(values)) if values else None
    (out / "manifest.json").write_text(json.dumps(dict(
        code="C002e", status="completed", scene=source["scene"], scale=scale, frames=frames,
        path_cost="8-neighbor step length * (1 + 8 * normalized RGB distance)",
        propagation="C002d supported neighbors seed unsupported components with original anchor IDs",
        ambiguity="reject if alternative depth differs >5% and path cost is <=1.15 x cheapest",
        depth_update="fixed original anchor midpoint; only accepted unsupported candidates",
        equal_frame_mean_mae_cm=summary, input_manifest_sha256=sha(metadata_path),
        script_sha256=sha(Path(__file__))), indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
