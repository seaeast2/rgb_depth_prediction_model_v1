"""Train and evaluate depth readers on patch tokens from frozen InfiniDepth."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results/infinidepth-pilot-001"
sys.path.insert(0, str(PILOT / "upstream"))
from InfiniDepth.model.model import InfiniDepth

INPUT_HW = (384, 512)
SEEDS = (17, 29, 43)
STEPS = 800
SAMPLES = 1024
JUMP = np.log(1.15)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def extract(model, rgb, taps):
    resized = cv2.resize(rgb, INPUT_HW[::-1], interpolation=cv2.INTER_AREA)
    image = torch.from_numpy(resized).cuda().permute(2, 0, 1)[None].float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        layers = model.pretrained.get_intermediate_layers(
            (image - model._mean) / model._std, n=taps, reshape=True
        )
    return torch.cat([layer.float() for layer in layers], dim=1)


def adjacent(depth, valid):
    pairs = ((depth[:, :-1], depth[:, 1:], valid[:, :-1] & valid[:, 1:]),
             (depth[:-1], depth[1:], valid[:-1] & valid[1:]))
    return pairs


def load_frames(directory, model, taps):
    manifest = json.loads((directory / "manifest.json").read_text())
    frames = []
    for row in manifest:
        for key in ("rgb", "depth"):
            file = directory / row[key]["path"]
            assert hashlib.sha256(file.read_bytes()).hexdigest() == row[key]["sha256"]
        rgb = cv2.cvtColor(cv2.imread(str(directory / row["rgb"]["path"])), cv2.COLOR_BGR2RGB)
        with np.load(directory / row["depth"]["path"]) as source:
            depth = np.squeeze(source["data"]).astype(np.float32)
        assert depth.shape == rgb.shape[:2], (depth.shape, rgb.shape)
        valid = np.isfinite(depth) & (depth >= 0.1) & (depth <= 80)
        edge = np.zeros_like(valid)
        for axis, (first, second, ok) in enumerate(adjacent(depth, valid)):
            jump = ok & (np.maximum(first, second) > 1.15 * np.minimum(first, second))
            if axis == 0:
                edge[:, :-1] |= jump
                edge[:, 1:] |= jump
            else:
                edge[:-1] |= jump
                edge[1:] |= jump
        assert valid.sum() >= SAMPLES
        tokens = extract(model, rgb, taps).clone()
        assert torch.isfinite(tokens).all() and not tokens.requires_grad
        frames.append((row, depth, valid, edge, tokens))
    scenes = {key: {row["scene"] for row, *_ in frames if row["split"] == key}
              for key in ("train", "val", "test")}
    assert len(set.union(*scenes.values())) == sum(map(len, scenes.values()))
    assert all(edge.any() for row, _, _, edge, _ in frames if row["split"] != "train")
    return frames


def features(tokens, indices, hw, mode):
    height, width = hw
    y, x = torch.div(indices, width, rounding_mode="floor"), indices % width
    grid = torch.stack(((x + 0.5) * (2 / width) - 1,
                        (y + 0.5) * (2 / height) - 1), dim=-1)
    source = tokens if mode == "E3" else tokens[:, tokens.shape[1] // 2:]
    sampled = F.grid_sample(source, grid[None, None], padding_mode="border",
                            align_corners=False)[0, :, 0].T
    return torch.cat((sampled, grid), dim=1)


def evaluate(head, frames, mode, prediction_dir=None):
    rows = []
    with torch.no_grad():
        for row, depth, valid, edge, tokens in frames:
            idx = torch.arange(depth.size, device="cuda")
            chunks = [head(features(tokens, part, depth.shape, mode)).flatten()
                      for part in idx.split(8192)]
            log_pred = torch.cat(chunks).reshape(depth.shape).cpu().numpy()
            if not np.isfinite(log_pred).all():
                raise RuntimeError(f"Non-finite predictions in {mode}")
            pred = np.exp(log_pred.clip(np.log(0.1), np.log(80)))
            error = np.abs(pred - depth)
            a, b, c = 0, 0, 0
            side_correct, side_total = 0, 0
            for (g0, g1, ok), (p0, p1, _) in zip(adjacent(depth, valid), adjacent(pred, valid)):
                safe0, safe1 = np.where(ok, g0, 1), np.where(ok, g1, 1)
                gt_jump = np.log(safe1) - np.log(safe0)
                pred_jump = np.log(p1) - np.log(p0)
                gt_edge = ok & (np.abs(gt_jump) > JUMP)
                pred_edge = ok & (np.abs(pred_jump) > JUMP)
                a += np.count_nonzero(gt_edge & pred_edge)
                b += np.count_nonzero(pred_edge)
                c += np.count_nonzero(gt_edge)
                midpoint = (np.log(safe0) + np.log(safe1)) / 2
                side_correct += np.count_nonzero(
                    gt_edge & ((np.log(p0) > midpoint) == (gt_jump < 0))
                    & ((np.log(p1) > midpoint) == (gt_jump > 0))
                )
                side_total += np.count_nonzero(gt_edge)
            measurements = dict(
                scene=row["scene"], frame=row["frame"], valid_pixels=int(valid.sum()),
                edge_pixels=int(edge.sum()), abs_rel=float((error[valid] / depth[valid]).mean()),
                mae_m=float(error[valid].mean()), edge_mae_m=float(error[edge].mean()),
                interior_mae_m=float(error[valid & ~edge].mean()),
                edge_f1=2 * a / (b + c), edge_pairs=int(side_total),
                correct_sides=side_correct / side_total,
            )
            rows.append(measurements)
            if prediction_dir:
                np.savez_compressed(prediction_dir / f"{row['scene']}-{row['frame']:04}.npz",
                                    depth=depth, prediction=pred, valid=valid, edge=edge)
    return rows


def scene_average(rows, key):
    scenes = sorted({row["scene"] for row in rows})
    return float(np.mean([np.mean([row[key] for row in rows if row["scene"] == scene])
                          for scene in scenes]))


def train(mode, seed, train_frames, val_frames, test_frames, output):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    first = train_frames[0]
    channels = first[-1].shape[1]
    dim = (channels if mode == "E3" else channels // 2) + 2
    head = (nn.Linear(dim, 1) if mode == "E1" else
            nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 64),
                          nn.GELU(), nn.Linear(64, 1))).cuda()
    nn.init.zeros_(head[-1].bias if isinstance(head, nn.Sequential) else head.bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    valid_indices = [np.flatnonzero(frame[2]) for frame in train_frames]
    best = float("inf")
    history = []
    for step in range(1, STEPS + 1):
        i = rng.integers(len(train_frames))
        _, depth, _, _, tokens = train_frames[i]
        idx = rng.choice(valid_indices[i], SAMPLES, replace=False)
        target = torch.from_numpy(np.log(depth.ravel()[idx])).cuda()
        inp = features(tokens, torch.from_numpy(idx).cuda(), depth.shape, mode)
        loss = F.l1_loss(head(inp).flatten(), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            score = scene_average(evaluate(head, val_frames, mode), "abs_rel")
            history.append(dict(step=step, val_abs_rel=score, train_batch_log_l1=float(loss.detach())))
            if score < best:
                best = score
                best_step = step
                selected = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
    head.load_state_dict(selected)
    path = output / f"{mode}-seed{seed}"
    path.mkdir()
    torch.save(dict(mode=mode, seed=seed, step=best_step, input_dim=dim, state_dict=selected),
               path / "head.pt")
    predictions = path / "predictions" if seed == SEEDS[0] else None
    if predictions:
        predictions.mkdir()
    rows = evaluate(head, test_frames, mode, predictions)
    metrics = {key: scene_average(rows, key) for key in
               ("abs_rel", "mae_m", "edge_mae_m", "interior_mae_m", "edge_f1", "correct_sides")}
    result = dict(mode=mode, seed=seed, parameters=sum(p.numel() for p in head.parameters()),
                  best_step=best_step, history=history, test_metrics=metrics, test_frames=rows)
    write_json(path / "metrics.json", result)
    print(mode, seed, metrics, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    output = args.run_dir / "run"
    output.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    checkpoint = PILOT / "infinidepth.ckpt"
    with checkpoint.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    model = InfiniDepth(model_path=str(checkpoint)).requires_grad_(False).eval()
    available = model.model_config["layer_idxs"]
    taps = [available[len(available) // 2 - 1], available[-1]]
    frames = load_frames(args.run_dir / "data", model, taps)
    assert all(parameter.grad is None for parameter in model.parameters())
    del model
    torch.cuda.empty_cache()
    splits = [[frame for frame in frames if frame[0]["split"] == name]
              for name in ("train", "val", "test")]
    write_json(output / "E0.json", dict(
        checkpoint_sha256=checkpoint_hash,
        upstream_revision=subprocess.check_output(
            ["git", "-C", str(PILOT / "upstream"), "rev-parse", "HEAD"], text=True).strip(),
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        input_hw=INPUT_HW, token_shape=list(frames[0][-1].shape), taps=taps,
        frozen_backbone=True, pid=os.getpid(), seeds=SEEDS, steps=STEPS,
        samples_per_step=SAMPLES, frames=[
            dict(scene=row["scene"], split=row["split"], frame=row["frame"],
                 depth_hw=list(depth.shape), valid_pixels=int(valid.sum()), edge_pixels=int(edge.sum()))
            for row, depth, valid, edge, _ in frames
        ],
    ))
    results = [train(mode, seed, *splits, output)
               for mode in ("E1", "E2", "E3") for seed in SEEDS]
    write_json(output / "summary.json", dict(
        results=results, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    ))
    with (output / "metrics.csv").open("w", newline="") as file:
        rows = [dict(mode=r["mode"], seed=r["seed"], **r["test_metrics"]) for r in results]
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
