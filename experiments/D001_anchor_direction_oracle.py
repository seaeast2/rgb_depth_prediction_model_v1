"""Freeze C002e direction alternatives and evaluate the three-action GT oracle."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from C002_cnn_confidence import FRAMES, ROOT, SOURCE, evaluate, export_ply, sha, write_csv
from C002e_propagate_anchors import BASE, propagation_paths

PROPAGATED = ROOT / "results/C002e-propagated-anchor-001"
ACTIONS = ("keep", "near", "far")
MOVE_THRESHOLD_M = 0.001


def direction_options(rgb, raw, target, anchors, orphan, supported):
    pixels, seeds, costs = propagation_paths(rgb, orphan, supported)
    raw_flat = raw.ravel()
    anchor_map = np.full(raw.size, -1, np.int64)
    anchor_map[target] = anchors
    seed_anchors = anchor_map[seeds]
    assert (seed_anchors >= 0).all()
    center_z = raw_flat[pixels]
    absolute_z = raw_flat[seed_anchors]
    relative_z = absolute_z[:, None] - center_z[None, :]
    # Seed rows are in raster order. argmin retains the first in exact ties.
    column = np.arange(len(pixels))
    cheapest_rows = costs.argmin(axis=0)
    cheapest_cost = costs[cheapest_rows, column]
    cheapest_anchor = np.where(np.isfinite(cheapest_cost), seed_anchors[cheapest_rows], -1)
    paths = []
    for sign in (-1, 1):
        directional_costs = np.where(sign * relative_z > 0, costs, np.inf)
        indices = directional_costs.argmin(axis=0)
        cost = directional_costs[indices, column]
        available = np.isfinite(cost)
        anchor = np.where(available, seed_anchors[indices], -1)
        entry = np.where(available, seeds[indices], -1)
        depth = np.where(available, absolute_z[indices], np.nan)
        paths.append((anchor, entry, depth, cost, available))
    return pixels, cheapest_anchor, cheapest_cost, paths


def diagnostics(path, rgb, pixels, action_map):
    h, w = rgb.shape[:2]
    display = rgb.copy().reshape(-1, 3)
    for action, color in enumerate(((255, 220, 0), (55, 139, 255), (255, 68, 51))):
        display[pixels[action_map == action]] = color
    canvas = Image.new("RGB", (2 * w, h + 24), "white")
    canvas.paste(Image.fromarray(rgb), (0, 24))
    canvas.paste(Image.fromarray(display.reshape(h, w, 3)), (w, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), "Original RGB", fill="black")
    draw.text((w + 5, 5), "GT oracle | blue: near, red: far, yellow: keep", fill="black")
    canvas.save(path)


def outcome(depth, pixels, action_map, options):
    result = depth.copy()
    result.ravel()[pixels] = options[np.arange(len(pixels)), action_map]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D001-anchor-direction-oracle-001")
    out = parser.parse_args().out
    d_manifest = json.loads((BASE / "manifest.json").read_text())
    scale = d_manifest["scale"]
    with np.load(SOURCE) as cache:
        rgb, intrinsics, extrinsics, source_raw, confidence = (
            cache[key][1:] for key in ("rgb", "intrinsics", "extrinsics", "depth", "confidence")
        )
    out.mkdir(exist_ok=False, parents=True)
    rows, coverage = [], []
    for i, frame in enumerate(FRAMES):
        d_ref = BASE / f"frame_{frame:02d}/depths.npz"
        e_ref = PROPAGATED / f"frame_{frame:02d}/depths.npz"
        with np.load(d_ref) as d:
            raw, base = d["passes_depth_m"][[0, -1]]
            selected, supported, gt, valid, edge, target, anchors = (
                d[key] for key in ("selected", "supported", "gt_m", "valid", "gt_boundary", "target_flat", "anchor_flat")
            )
        orphan = selected & ~supported
        assert np.array_equal(raw, source_raw[i] * scale)
        assert np.array_equal(base[orphan], raw[orphan])
        pixels, best_anchor, best_cost, paths = direction_options(
            rgb[i], raw, target, anchors, orphan, supported
        )
        with np.load(e_ref) as e:
            actual = e["passes_depth_m"][-1]
            e_accepted = e["accepted"].ravel()[pixels]
            assert np.array_equal(e["target_flat"], pixels)
            assert np.array_equal(e["anchor_flat"], best_anchor)
            assert np.array_equal(e["best_cost"], best_cost)

        index = np.arange(len(pixels))
        center_z = base.ravel()[pixels]
        gt_z = gt.ravel()[pixels]
        gt_valid = valid.ravel()[pixels]
        options = np.column_stack((center_z, paths[0][2], paths[1][2]))
        available = np.column_stack((np.ones(len(pixels), bool), paths[0][4], paths[1][4]))
        errors = np.where(available & gt_valid[:, None], np.abs(options - gt_z[:, None]), np.inf)
        # Stable ties prefer keep, then the cheaper directional anchor and near thereafter.
        move = np.where((errors[:, 1] < errors[:, 2]) |
                        ((errors[:, 1] == errors[:, 2]) & (paths[0][3] <= paths[1][3])), 1, 2)
        oracle = np.where(errors[index, move] < errors[:, 0], move, 0)
        best_depth = np.where(best_anchor >= 0, raw.ravel()[best_anchor], center_z)
        direct_choice = np.where(e_accepted & (best_depth < center_z), 1,
                                 np.where(e_accepted & (best_depth > center_z), 2, 0))
        assert np.array_equal(options[index[e_accepted], direct_choice[e_accepted]], best_depth[e_accepted])
        direct = outcome(base, pixels, direct_choice, options)
        corrected = outcome(base, pixels, oracle, options)
        assert np.array_equal(corrected[~orphan], base[~orphan])
        assert np.array_equal(direct[~orphan], base[~orphan])
        has_both = np.zeros(raw.shape, bool)
        has_both.ravel()[pixels] = available[:, 1:].all(axis=1)
        areas = dict(all=valid, boundary=edge, orphan=orphan, orphan_boundary=orphan & edge,
                     both_directions=has_both, outside_orphan=~orphan)
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        for name, depth in (("keep", base), ("C002e_final", actual), ("C002e_direct", direct),
                            ("oracle", corrected)):
            evaluate(rows, frame, None, name, depth, base, gt, valid, areas)
            export_ply(folder, name, depth, rgb[i], intrinsics[i], extrinsics[i], scale, orphan,
                       np.abs(depth - base) >= MOVE_THRESHOLD_M)
        sorted_errors = np.sort(errors[gt_valid], axis=1)
        margin = np.full(len(pixels), np.nan, dtype=np.float32)
        margin[gt_valid] = (sorted_errors[:, 1] - sorted_errors[:, 0]) * 100
        opposite = (oracle != 0) & ((options[index, oracle] - center_z) * (best_depth - center_z) < 0)
        np.savez_compressed(folder / "candidates.npz", target_flat=pixels, actions=np.array(ACTIONS),
                            candidate_depth_m=options, available=available,
                            anchor_flat=np.stack((paths[0][0], paths[1][0]), axis=1),
                            entry_seed_flat=np.stack((paths[0][1], paths[1][1]), axis=1),
                            path_cost=np.stack((paths[0][3], paths[1][3]), axis=1),
                            gt_m=gt_z, gt_valid=gt_valid, error_m=errors, oracle_action=oracle,
                            oracle_margin_cm=margin, c002e_accepted=e_accepted,
                            c002e_best_anchor_flat=best_anchor, c002e_best_cost=best_cost,
                            confidence=confidence[i], evaluated_orphan=orphan, gt_boundary=edge)
        diagnostics(folder / "oracle_directions.png", rgb[i], pixels, oracle)
        stats = dict(frame=frame, pixels=len(pixels), valid=int(gt_valid.sum()),
                     both_directions=int((available[:, 1:].all(1) & gt_valid).sum()),
                     keep=int((gt_valid & (oracle == 0)).sum()), near=int((gt_valid & (oracle == 1)).sum()),
                     far=int((gt_valid & (oracle == 2)).sum()), opposite=int((gt_valid & opposite).sum()),
                     c002d_arrays_sha256=sha(d_ref), c002e_arrays_sha256=sha(e_ref))
        coverage.append(stats)
        print(stats, flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "coverage_frames.csv", coverage)
    summary = {}
    for method in ("keep", "C002e_final", "C002e_direct", "oracle"):
        summary[method] = {
            area: float(np.mean([row["mae_cm"] for row in rows
                                 if row["mode"] == method and row["area"] == area]))
            for area in ("all", "boundary", "orphan", "orphan_boundary", "both_directions")
        }
    manifest = dict(code="D001", status="completed", scene=d_manifest["scene"], scale=scale,
                    frames=coverage, actions=ACTIONS, equal_frame_mean_mae_cm=summary,
                    candidate_rule="cheapest reachable original anchor per side of raw center Z",
                    gt_rule="minimum destination absolute Z error; keep then lower path cost on ties",
                    source_sha256=sha(SOURCE), script_sha256=sha(Path(__file__)),
                    plan_sha256=sha(ROOT / "docs/D001_anchor_direction_learning_plan.md"),
                    path_code_sha256=sha(Path(__file__).with_name("C002e_propagate_anchors.py")))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
