"""Cache InfiniDepth queries exactly at the D011 RGB pixel centers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "hypersim": ("results/D006-joint-four-view-001/joint_inference/predictions.npz", (0, 10, 20, 30)),
    "kitti": ("results/D007-kitti-linear-transfer-001/depths.npz", None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from InfiniDepth.model.model import InfiniDepth, _make_dense_query_coord

    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = InfiniDepth(model_path=str(args.checkpoint.resolve())).eval()
    print(torch.cuda.get_device_name(), flush=True)
    records = {}
    for name, (path, default_frames) in INPUTS.items():
        with np.load(ROOT / path) as data:
            rgb = data["rgb"]
            frames = np.array(default_frames if default_frames is not None else data["frames"])
        h, w = rgb.shape[1:3]
        assert h % 16 == w % 16 == 0
        coords = _make_dense_query_coord(1, h, w, torch.device("cuda"))
        predictions = []
        for frame, image in zip(frames, rgb):
            x = torch.from_numpy(image.copy()).cuda().permute(2, 0, 1)[None].float() / 255.0
            depth, _ = model.inference(x, coords)
            depth = depth.float().cpu().numpy().reshape(h, w)
            assert np.isfinite(depth).all() and (depth > 0).all()
            print(name, int(frame), depth.shape, float(depth.min()), float(depth.max()), flush=True)
            predictions.append(depth)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        np.savez_compressed(args.out / f"{name}.npz", frames=frames, depth=predictions, rgb_sha256=digest)
        records[name] = dict(rgb_sha256=digest, source=path, frames=frames.tolist(), shape=[h,w])
    with args.checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, checkpoint_sha256=checkpoint_sha256,
                    upstream_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.upstream,text=True).strip(),
                    query="same RGB grid and pixel centers as D011, model-native depth", domains=records)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
