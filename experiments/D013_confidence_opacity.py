"""Render VGGT-Ω KITTI points with confidence-based per-vertex opacity."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata

from D006_joint_view_comparison import project, unproject

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/D007-kitti-linear-transfer-001/depths.npz"
ALPHA_MIN = 0.35
OPAQUE_RANK = 0.50
EDGE_THRESHOLD = 0.05
BACKGROUND = 29 / 255


def confidence_opacity(confidence):
    flat = confidence.reshape(len(confidence), -1)
    rank = (rankdata(flat, axis=1, method="average") - 1) / (flat.shape[1] - 1)
    opacity = ALPHA_MIN + (1 - ALPHA_MIN) * np.clip(rank / OPAQUE_RANK, 0, 1)
    return opacity.reshape(confidence.shape).astype(np.float32)


def edge_mask(depth):
    kernel = np.ones((3, 3), np.uint8)
    def spread(z):
        high = cv2.dilate(z, kernel, borderType=cv2.BORDER_REPLICATE)
        low = cv2.erode(z, kernel, borderType=cv2.BORDER_REPLICATE)
        return (high - low) / z
    return np.stack([spread(z) > EDGE_THRESHOLD for z in depth])


def point_data(world, rgb):
    fields = [(name, "<f4") for name in "xyz"]
    fields += [(name, "u1") for name in ("red", "green", "blue", "alpha")]
    payload = np.empty(len(world), dtype=fields)
    for i, name in enumerate("xyz"):
        payload[name] = world[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        payload[name] = rgb[:, i]
    return payload


def write_rgba_ply(path, payload, opacity):
    payload["alpha"] = np.rint(opacity.ravel() * 255).astype(np.uint8)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(payload)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar alpha\nend_header\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(header)
        payload.tofile(stream)
    assert path.stat().st_size == len(header) + payload.nbytes


def pixel_layers(world, k, pose, shape):
    """Group projected point IDs by pixel and sort each group front to back."""
    z, pixels, visible = project(world, k, pose, shape)
    ids = np.flatnonzero(visible)
    grouped = ids[np.lexsort((z[ids], pixels[ids]))]
    _, first, counts = np.unique(pixels[grouped], return_index=True, return_counts=True)
    order = np.argsort(counts, kind="stable")[::-1]
    pix = pixels[grouped[first[order]]]
    starts = first[order]
    sizes = counts[order]
    layer_counts = np.cumsum(np.bincount(sizes)[::-1])[::-1]
    for layer in range(len(layer_counts) - 1):
        n = layer_counts[layer + 1]
        yield pix[:n], grouped[starts[:n] + layer]


def composite(layers, rgb, opacity, shape):
    canvas = np.zeros((np.prod(shape), 3), np.float32)
    remaining = np.ones(len(canvas), np.float32)
    behind = np.zeros(len(canvas), np.float32)
    for i, (pixels, ids) in enumerate(layers):
        alpha = opacity[ids]
        weight = remaining[pixels] * alpha
        canvas[pixels] += weight[:, None] * rgb[ids]
        remaining[pixels] *= 1 - alpha
        if i:
            behind[pixels] += weight
    canvas += remaining[:, None] * BACKGROUND
    pixels = layers[0][0]
    return np.rint(canvas.reshape(*shape,3)*255).astype(np.uint8), dict(
        occupied_pixels=len(pixels), multi_layer_pixels=len(layers[1][0]) if len(layers)>1 else 0,
        mean_behind_point_weight=float(behind[pixels].mean()),
        mean_background_weight=float(remaining[pixels].mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.source) as d:
        depth, rgb, confidence, intrinsics, poses, frames, scale = (d[k] for k in
            ("raw", "rgb", "confidence", "intrinsics", "world_to_camera", "frames", "scale"))
    assert (depth > 0).all() and np.isfinite(depth).all() and np.isfinite(confidence).all()
    global_opacity = confidence_opacity(confidence)
    edge = edge_mask(depth)
    alpha = {
        "opaque": np.ones(depth.shape, dtype=np.float32),
        "confidence": global_opacity,
        "boundary_confidence": np.where(edge,global_opacity,1),
    }
    world = np.concatenate([unproject(z,k,p) for z,k,p in zip(depth,intrinsics,poses)]).astype(np.float32)
    assert np.isfinite(world).all()
    payload = point_data(world,rgb.reshape(-1,3))
    for label, values in alpha.items():
        assert np.min(values) >= np.float32(ALPHA_MIN)
        write_rgba_ply(args.out/f"{label}_rgba.ply",payload,values)
    np.savez_compressed(args.out/"opacity.npz",frames=frames,raw_confidence=confidence,boundary=edge,**alpha)

    h,w = depth.shape[-2:]
    front = poses[0].copy()
    side = front.copy()
    side[:,3] += np.array([-0.13, 0, 0.01], dtype=np.float32)
    canvas = Image.new("RGB",(3*w, 2*(h+24)),"white")
    draw = ImageDraw.Draw(canvas)
    stats = {}
    colors = rgb.reshape(-1,3).astype(np.float32) / 255
    names = ("Opaque", "Confidence (whole frame)", "Confidence (boundary only)")
    for i,(view,pose) in enumerate((("Front",front),("Side offset",side))):
        layers = tuple(pixel_layers(world,intrinsics[0],pose,(h,w)))
        stats[view] = {}
        for j,(label,values) in enumerate(alpha.items()):
            rendered, stats[view][label] = composite(layers,colors,values.ravel(),(h,w))
            Image.fromarray(rendered).save(args.out/f"{'front' if i==0 else 'side'}_{label}.png")
            x,y = j*w,i*(h+24)
            canvas.paste(Image.fromarray(rendered),(x,y+24))
            draw.text((x+5,y+5),f"{view} | {names[j]}",fill="black")
    canvas.save(args.out/"comparison.png")
    with args.source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream,"sha256").hexdigest()
    manifest = dict(code="D013",status="completed",source=str(args.source),
                    source_sha256=source_hash,frames=frames.tolist(),vertex_count=len(world),
                    boundary_points=int(edge.sum()),alpha_min=ALPHA_MIN,opaque_rank=OPAQUE_RANK,
                    boundary="3x3 local Z range divided by center > 0.05",render="CPU front-to-back pixel splats",
                    side_translation_world_unit=0.13,scale_m_per_unit=float(scale),render_stats=stats,
                    opacity_stats={name: dict(attenuated_points=int((a<1).sum()),
                        mean_alpha=float(a.mean()), min_alpha=float(a.min())) for name,a in alpha.items()})
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
