"""Export P26-style depth-boundary filtered PLYs for four-frame VGGT-Omega scenes."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/vggt-omega-train-scenes-001"
DEST = ROOT / "results/vggt-omega-train-scenes-001-filtered"
H, W = 384, 512
FRAME_COUNT = 4
POINTS_PER_FRAME = H * W
PLY_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


def write_ply(path: Path, points: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(header)
        points.tofile(stream)
    assert path.stat().st_size == len(header) + points.nbytes


def main() -> None:
    DEST.mkdir(exist_ok=False)
    summary = {
        "filter": "P26 edge_3x3_3pct and edge_3x3_5pct",
        "rule": "(3x3 local max depth - min depth) / max(abs(center depth), 1e-6) <= threshold; edge padding",
        "action": "remove points only; retained XYZ and RGB are unchanged",
        "depth_units": "VGGT-Omega model-relative scale",
        "scenes": {},
    }
    for scene_dir in sorted(SOURCE.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene = scene_dir.name
        cache_path = scene_dir / "predictions.npz"
        ply_path = scene_dir / f"{scene}.ply"
        with np.load(cache_path) as cache:
            depth = cache["depth"].astype(np.float32)
        assert depth.shape == (FRAME_COUNT, H, W), (scene, depth.shape)
        assert np.isfinite(depth).all() and (depth > 0).all()

        header_bytes = 0
        with ply_path.open("rb") as stream:
            while True:
                line = stream.readline()
                header_bytes += len(line)
                if line == b"end_header\n":
                    break
            assert b"format binary_little_endian 1.0" in ply_path.read_bytes()[:header_bytes]
            vertices = np.fromfile(stream, dtype=PLY_DTYPE)
        assert len(vertices) == FRAME_COUNT * POINTS_PER_FRAME, (scene, len(vertices))
        out_dir = DEST / scene
        out_dir.mkdir()
        scene_summary = {}
        for threshold, label in ((0.03, "edge_3x3_3pct"), (0.05, "edge_3x3_5pct")):
            shape = np.ones((3, 3), dtype=np.uint8)
            local_range = np.stack([
                cv2.dilate(frame, shape, borderType=cv2.BORDER_REPLICATE)
                - cv2.erode(frame, shape, borderType=cv2.BORDER_REPLICATE)
                for frame in depth
            ])
            relative_jump = local_range / np.maximum(np.abs(depth), 1e-6)
            keep = relative_jump <= threshold
            flat_keep = keep.reshape(-1)
            output_path = out_dir / f"{label}.ply"
            write_ply(output_path, vertices[flat_keep])
            scene_summary[label] = {
                "threshold": threshold,
                "input_vertices": int(len(vertices)),
                "retained_vertices": int(flat_keep.sum()),
                "removed_vertices": int((~flat_keep).sum()),
                "retained_fraction": float(flat_keep.mean()),
                "ply": str(output_path.relative_to(ROOT)),
            }
        summary["scenes"][scene] = scene_summary
    (DEST / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
