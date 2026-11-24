"""Stop D004's confidence-gated moves partway to their original destinations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from C002_cnn_confidence import FRAMES, ROOT, evaluate, export_ply, sha, write_csv
from D001_anchor_direction_oracle import BASE, MOVE_THRESHOLD_M
from D002_anchor_direction_tree import D001, load_inputs

D004 = ROOT / "results/D004-confidence-gate-001"
MODELS = ("tree", "linear", "rbf")
DEFAULT_PASSES = 3


def draw_movement(path, rgb, moves):
    columns = len(moves) + 1
    fig, axes = plt.subplots(1, columns, figsize=(3 * columns, 3.4), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    cmap = plt.colormaps["coolwarm"].copy()
    cmap.set_bad("#252525")
    for ax, (name, delta) in zip(axes[1:], moves.items()):
        delta = delta * 100
        im = ax.imshow(np.ma.masked_where(np.abs(delta) < 0.1, delta), cmap=cmap, vmin=-25, vmax=25)
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1:], shrink=0.75, label="Camera Z change (cm; clipped at ±25)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D005-partial-anchor-moves-001")
    parser.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be at least 1")
    passes = tuple(range(1, args.passes + 1))
    out = args.out
    d001 = json.loads((D001 / "manifest.json").read_text())
    (rgbs, intrinsics, extrinsics, _, _), source_inputs = load_inputs(d001)
    out.mkdir(parents=True, exist_ok=False)
    rows, movement, hashes = [], [], {}
    for i, frame in enumerate(FRAMES):
        frame_name = f"frame_{frame:02d}"
        gate_file = D004 / frame_name / "gated_depths.npz"
        base_file = BASE / frame_name / "depths.npz"
        with np.load(gate_file) as gate, np.load(base_file) as ref:
            baseline, orphan, planar = (gate[key] for key in (
                "baseline_m", "orphan", "gt_sloped_planar_proxy"
            ))
            assert np.array_equal(baseline, ref["passes_depth_m"][-1])
            gt, valid, edge = (ref[key] for key in ("gt_m", "valid", "gt_boundary"))
            goals = {m: gate[f"{m}_bottom05_depth_m"] for m in MODELS}
        assert all(np.array_equal(z[~orphan], baseline[~orphan]) for z in goals.values())
        hashes[str(frame)] = {"d004_gate": sha(gate_file), "c002d_reference": sha(base_file)}
        folder = out / frame_name
        folder.mkdir()
        areas = dict(all=valid, boundary=edge, orphan=orphan, orphan_boundary=orphan & edge,
                     orphan_sloped_planar=orphan & planar)
        evaluate(rows, frame, None, "baseline", baseline, baseline, gt, valid, areas)
        arrays = dict(baseline_m=baseline, orphan=orphan)
        for model, goal in goals.items():
            z = baseline.copy()
            moves = {}
            common = valid & (np.abs(goal - baseline) >= MOVE_THRESHOLD_M)
            goal_distance = np.abs(goal - baseline)
            for step in (*passes, 0):
                if step:
                    z = np.where(orphan, z + (goal - z) * 0.5, baseline)
                    tag = f"pass_{step:02d}"
                    name = f"{step} pass ({(1 - 2**-step):.1%})"
                    fraction = 1 - 2 ** -step
                else:
                    tag = "d004_full"
                    z = goal
                    name = "D004 full (100%)"
                    fraction = 1.0
                assert np.allclose(z[orphan] - baseline[orphan], fraction * (goal - baseline)[orphan],
                                   atol=2e-6, rtol=1e-5)
                assert np.array_equal(z[~orphan], baseline[~orphan])
                shifted = np.abs(z - baseline)
                label = f"{model}_{tag}"
                evaluate(rows, frame, None, label, z, baseline, gt, valid, areas)
                movement.append(dict(frame=frame, model=model, variant=tag, fraction=fraction,
                                     eligible_movers=int(common.sum()),
                                     moved_at_least_1mm=int((shifted >= MOVE_THRESHOLD_M).sum()),
                                     within_1mm_of_goal=int((common & (np.abs(goal - z) < MOVE_THRESHOLD_M)).sum()),
                                     mean_move_cm=float(shifted[common].mean() * 100) if common.any() else None,
                                     mean_initial_goal_distance_cm=float(goal_distance[common].mean() * 100)
                                     if common.any() else None))
                if step:
                    export_ply(folder, label, z, rgbs[i], intrinsics[i], extrinsics[i],
                               d001["scale"], orphan, shifted >= MOVE_THRESHOLD_M)
                arrays[f"{label}_depth_m"] = z
                moves[name] = z - baseline
            draw_movement(folder / f"{model}_movement.png", rgbs[i], moves)
        np.savez_compressed(folder / "depths.npz", **arrays)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "movement_frames.csv", movement)
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        summary[mode] = {}
        for area in areas:
            values = [r["mae_cm"] for r in rows if r["mode"] == mode and r["area"] == area
                      and r["mae_cm"] is not None]
            summary[mode][area] = float(np.mean(values)) if values else None
    (out / "manifest.json").write_text(json.dumps(dict(
        code="D005", status="completed", scene=d001["scene"], confidence_gate="D004 bottom05",
        update="half the remaining distance to the same D004 destination",
        passes=passes, fractions=[1 - 2 ** -n for n in passes],
        d004_manifest_sha256=sha(D004 / "manifest.json"), frames_input_hashes=hashes,
        script_sha256=sha(Path(__file__)), source_inputs=source_inputs,
        equal_frame_mean_mae_cm=summary), indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
