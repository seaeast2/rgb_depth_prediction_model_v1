"""Compare seeded surface masks with and without frozen DINOv3 features."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import torch
import torch.nn.functional as F

from run import kitti_frames, TEST, evaluate, plt

ROOT = Path("results/infinidepth-pilot-001")
sys.path.insert(0, str(ROOT / "upstream"))
from InfiniDepth.model.model import InfiniDepth


@torch.inference_mode()
def tokens(model, rgb):
    image = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        final, = model.pretrained.get_intermediate_layers(
            (image - model._mean) / model._std, n=1, reshape=True)
    upsampled = F.interpolate(final.float(), size=rgb.shape[:2],
                               mode="bilinear", align_corners=False)
    return F.normalize(upsampled, dim=1)[0].permute(1, 2, 0).cpu().numpy()


def predict(frame, features):
    rgb = frame["rgb"].astype(np.float32) / 255
    depth = np.log(frame["depth"])
    ys, xs = np.nonzero(frame["mask"])
    # Same loose ROI and seed clicks for both variants. Ignore rail rows in scoring.
    a, b, c, d = ys.min(), ys.max()+1, xs.min()-7, xs.max()+8
    rgb, depth = rgb[a:b,c:d], depth[a:b,c:d]
    idx = np.arange(depth.size).reshape(depth.shape)
    records = []
    for axis in (0, 1):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(None, -1)
        left = tuple(sl)
        sl[axis] = slice(1, None)
        right = tuple(sl)
        weight = .025 + np.linalg.norm(rgb[left]-rgb[right], axis=-1)
        weight += 2 * np.abs(depth[left]-depth[right])
        if features is not None:
            feat = features[a:b,c:d]
            weight += 4 * np.maximum(0, 1 - (feat[left] * feat[right]).sum(-1))
        records.append((idx[left].ravel(),idx[right].ravel(),weight.ravel()))
    start, end, weight = [np.concatenate(column) for column in zip(*records)]
    graph = coo_matrix((weight,(start,end)),shape=(idx.size,idx.size)).tocsr()
    middle = int(np.median(frame["y"]))
    seed_row = min(frame["y"],key=lambda y: abs(y-middle))
    seed_col = int(np.median(np.flatnonzero(frame["mask"][seed_row])))
    foreground_seed = idx[seed_row-a,seed_col-c]
    background_seeds = np.r_[idx[:,0],idx[:,-1]]
    fg = dijkstra(graph, directed=False, indices=foreground_seed)
    bg = dijkstra(graph, directed=False, indices=background_seeds,min_only=True)
    mask = np.zeros(frame["mask"].shape,bool)
    mask[a:b,c:d] = (fg < bg).reshape(idx.shape)
    mask[~np.isin(np.arange(mask.shape[0]),frame["y"])] = False
    return mask, [seed_col,int(seed_row)], [int(c),int(a),int(d),int(b)]


def main(root):
    directory = root / "KITTI" / "E5"
    directory.mkdir()
    frames = kitti_frames()
    model_path = json.loads((root / "KITTI" / "metrics.json").read_text())["E4"]["cylinder"]
    cylinder = (np.array(model_path["point"]), np.array(model_path["axis"]), model_path["radius"])
    backbone = InfiniDepth(model_path=str(ROOT / "infinidepth.ckpt")).eval().requires_grad_(False)
    results = {}
    fig, axes = plt.subplots(2,3,figsize=(7,7),layout="constrained")
    encoded = {i: tokens(backbone,frames[i]["rgb"]) for i in TEST}
    for col, label in enumerate(("manual","rgb-depth","rgb-depth-dino")):
        variant = frames.copy()
        masks = {}
        for row, i in enumerate(TEST):
            f = frames[i]
            mask, seed, roi = predict(f, encoded[i] if col == 2 else None)
            if col == 0:
                mask = f["mask"]
            variant[i] = dict(f, mask=mask)
            p = np.count_nonzero(mask & f["mask"])
            masks[i] = dict(mask_iou=float(p/np.count_nonzero(mask | f["mask"])),
                            false_positive=int((mask & ~f["mask"]).sum()), seed=seed, roi=roi)
            ax = axes[row,col]
            ax.imshow(f["rgb"])
            ax.contour(f["mask"],levels=[.5],colors=["lime"],linewidths=.8)
            if col:
                ax.contour(mask,levels=[.5],colors=["magenta"],linewidths=.7)
            x0,y0,x1,y1=roi
            ax.set(xlim=(x0-2,x1+2),ylim=(y1+2,y0-2),title=f"Frame {i} | {label}")
            ax.axis("off")
        evaluation, _, _ = evaluate(variant, cylinder, directory / label)
        for row in evaluation["frames"]:
            i = row["frame"]
            depth = np.load(directory / label / f"frame-{i}.npz")["applied"]
            masks[i]["changed_outside_manual"] = int((depth & ~frames[i]["mask"]).sum())
        results[label] = masks
    fig.suptitle("KITTI seed-based ROI segmentation | Green: manual / Magenta: predicted")
    fig.savefig(directory / "masks.png",dpi=145)
    (directory / "metrics.json").write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(), checkpoint="InfiniDepth depth-trained DINOv3",
        layer="23 (zero based)", fit_model="KITTI E4 fixed", records=results),indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
