"""Compare linear and RBF SVM classifiers on the frozen D001 candidates."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from C002_cnn_confidence import FRAMES, ROOT, evaluate, export_ply, sha, write_csv
from D001_anchor_direction_oracle import ACTIONS, BASE, MOVE_THRESHOLD_M, outcome
from D002_anchor_direction_tree import D001, FEATURES, load_inputs

D002 = ROOT / "results/D002-anchor-direction-tree-001"
KERNELS = ("linear", "rbf")
SEED = 17


def input_features(near, far, available):
    # Each side contributes its own features; shared features appear once.
    names = (*FEATURES[:3], *("near_" + x for x in FEATURES[3:8]),
             *("far_" + x for x in FEATURES[3:8]), "near_available",
             "far_available", FEATURES[14], FEATURES[15])
    features = np.column_stack((near[:, :8], far[:, 3:8], available[:, 1:],
                                near[:, 14:16]))
    assert features.shape[1] == len(names) and np.isfinite(features).all()
    return features, names


def draw_directions(path, rgb, target, actions):
    h, w = rgb.shape[:2]
    palette = np.array([(255, 220, 0), (55, 139, 255), (255, 68, 51)], np.uint8)
    canvas = Image.new("RGB", (3 * w, h + 24), "white")
    canvas.paste(Image.fromarray(rgb), (0, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), "RGB | blue: near, red: far, yellow: keep", fill="black")
    for i, kernel in enumerate(KERNELS, start=1):
        panel = rgb.copy()
        panel.reshape(-1, 3)[target] = palette[actions[kernel]]
        canvas.paste(Image.fromarray(panel), (w * i, 24))
        draw.text((w * i + 5, 5), f"{kernel.upper()} SVM", fill="black")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/D003-anchor-direction-svm-001")
    out = parser.parse_args().out
    d001 = json.loads((D001 / "manifest.json").read_text())
    d002 = json.loads((D002 / "manifest.json").read_text())
    (rgb, intrinsics, extrinsics, _, _), sources = load_inputs(d001)
    cache, hashes = {}, {}
    for frame in FRAMES:
        source = D001 / f"frame_{frame:02d}/candidates.npz"
        features = D002 / f"frame_{frame:02d}/predictions.npz"
        candidate_sha = sha(source)
        assert candidate_sha == d002["candidate_sha256"][str(frame)]
        with np.load(source) as cand, np.load(features) as feats:
            target = cand["target_flat"]
            options = cand["candidate_depth_m"]
            available = cand["available"]
            assert np.array_equal(target, feats["target_flat"])
            assert np.array_equal(options, feats["candidate_depth_m"], equal_nan=True)
            assert np.array_equal(available, feats["available"])
            x, names = input_features(feats["near_features"], feats["far_features"], available)
            cache[frame] = dict(x=x, target=target, options=options, available=available,
                                labels=cand["oracle_action"], valid=cand["gt_valid"],
                                orphan=cand["evaluated_orphan"])
        hashes[str(frame)] = dict(candidate_sha256=candidate_sha, d002_features_sha256=sha(features))
    out.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    for i, frame in enumerate(FRAMES):
        heldout = cache[frame]
        train_frames = [f for f in FRAMES if f != frame]
        features, labels, weights = [], [], []
        for train in (cache[f] for f in train_frames):
            valid = train["valid"]
            features.append(train["x"][valid])
            labels.append(train["labels"][valid])
            weights.append(np.full(valid.sum(), 1 / valid.sum()))
        x, y, weights = (
            np.concatenate(features), np.concatenate(labels), np.concatenate(weights)
        )
        weights /= weights.mean()
        scaler = StandardScaler().fit(x, sample_weight=weights)
        x_train, x_test = scaler.transform(x), scaler.transform(heldout["x"])
        target, available = heldout["target"], heldout["available"]
        folder = out / f"frame_{frame:02d}"
        folder.mkdir()
        predictions, models = {}, {}
        for kernel in KERNELS:
            model = SVC(kernel=kernel, C=1.0, gamma="scale", decision_function_shape="ovr",
                        random_state=SEED)
            model.fit(x_train, y, sample_weight=weights)
            assert np.array_equal(model.classes_, np.arange(len(ACTIONS)))
            scores = np.where(available, model.decision_function(x_test), -np.inf)
            action = scores.argmax(axis=1)
            assert available[np.arange(len(target)), action].all()
            predictions[kernel] = (action, scores)
            models[kernel] = model
        # GT evaluation is done after the two policies have made their choices.
        with np.load(BASE / f"frame_{frame:02d}/depths.npz") as data:
            baseline = data["passes_depth_m"][-1]
            gt, valid, edge = (data[key] for key in ("gt_m", "valid", "gt_boundary"))
        actions = {}
        for kernel, (action, scores) in predictions.items():
            depth = outcome(baseline, target, action, heldout["options"])
            orphan = heldout["orphan"]
            assert np.array_equal(depth[~orphan], baseline[~orphan])
            changed = np.abs(depth - baseline) >= MOVE_THRESHOLD_M
            error_delta = np.abs(depth - gt) - np.abs(baseline - gt)
            evaluate(rows, frame, SEED, kernel, depth, baseline, gt, valid,
                     dict(all=valid, boundary=edge, orphan=orphan, orphan_boundary=edge & orphan))
            np.savez_compressed(folder / f"{kernel}.npz", action=action, scores=scores, depth_m=depth,
                                target_flat=target, available=available, error_delta_m=error_delta,
                                moved_at_least_1mm=changed, orphan=orphan)
            actions[kernel] = action
            export_ply(folder, kernel, depth, rgb[i], intrinsics[i], extrinsics[i], d001["scale"],
                       orphan, changed)
            count = np.bincount(action, minlength=3)
            moved_error = error_delta[changed & valid]
            details.append(dict(frame=frame, kernel=kernel, train_frames=train_frames,
                                training_samples=len(y), oracle_matches=int((action == heldout["labels"]).sum()),
                                total=len(action), keep=int(count[0]), near=int(count[1]), far=int(count[2]),
                                moved_at_least_1mm=int(changed.sum()), improved=int((moved_error < -1e-6).sum()),
                                worsened=int((moved_error > 1e-6).sum()),
                                support_vectors=int(models[kernel].n_support_.sum())))
        joblib.dump(dict(features=names, train_frames=train_frames, scaler=scaler, models=models),
                    folder / "models.joblib")
        draw_directions(folder / "directions.png", rgb[i], target, actions)
        print(frame, {k: int((predictions[k][0] == heldout["labels"]).sum()) for k in KERNELS}, flush=True)
    write_csv(out / "metrics_frames.csv", rows)
    write_csv(out / "decisions_frames.csv", details)
    summary = {
        kernel: {area: float(np.mean([row["mae_cm"] for row in rows
                                      if row["mode"] == kernel and row["area"] == area]))
                 for area in ("all", "boundary", "orphan", "orphan_boundary")}
        for kernel in KERNELS
    }
    (out / "manifest.json").write_text(json.dumps(dict(
        code="D003", status="completed", scene=d001["scene"], sklearn=sklearn_version,
        kernels=KERNELS, C=1.0, rbf_gamma="scale", seed=SEED, actions=ACTIONS,
        features=names, frame_weighting="equal total weight per training frame",
        standardization="weighted training frame statistics only",
        masking="unavailable candidate actions have score minus infinity",
        equal_frame_mean_mae_cm=summary, d001_baselines=d001["equal_frame_mean_mae_cm"],
        d002_baseline=d002["equal_frame_mean_mae_cm"], folds=details, source_inputs=sources,
        candidate_inputs=hashes, script_sha256=sha(Path(__file__))), indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
