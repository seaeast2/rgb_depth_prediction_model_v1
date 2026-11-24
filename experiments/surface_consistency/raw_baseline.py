"""Export unaligned InfiniDepth per view in camera coordinates."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from run import TEST, kitti_frames, ply
root = Path("results/infinidepth-pilot-001")
sys.path.insert(0, str(root / "upstream"))
from InfiniDepth.model.model import InfiniDepth, _make_dense_query_coord

directory = Path(sys.argv[1]) / "KITTI" / "E1" / "raw"
directory.mkdir()
model = InfiniDepth(model_path=str(root / "infinidepth.ckpt")).eval()
frames = kitti_frames()
records = []
for idx in TEST:
    f = frames[idx]
    h, w = f["depth"].shape
    image = torch.from_numpy(f["rgb"]).cuda().permute(2, 0, 1)[None].float() / 255
    coords = _make_dense_query_coord(1, h, w, image.device)
    depth, _ = model.inference(image, coords)
    depth = depth.reshape(h,w).float().cpu().numpy()
    # RQ factors the projection into K and a world-to-camera rotation.
    from scipy.linalg import rq
    k, rotation = rq(f["camera"][:, :3])
    signs = np.diag(np.where(np.diag(k) >= 0, 1, -1))
    k = k @ signs
    y,x = np.indices((h,w))
    camera_rays = np.stack((x,y,np.ones_like(x)),axis=-1) @ np.linalg.inv(k).T
    cloud = camera_rays * depth[...,None]
    ply(directory / f"frame-{idx}-scene.ply",cloud.reshape(-1,3),f["rgb"].reshape(-1,3))
    ply(directory / f"frame-{idx}-pole.ply",cloud[f["mask"]],f["rgb"][f["mask"]])
    np.savez_compressed(directory / f"frame-{idx}.npz",depth=depth,mask=f["mask"],intrinsics=k)
    records.append(dict(frame=idx, pole_pixels=int(f["mask"].sum()),
                        raw_pole_median=float(np.median(depth[f["mask"]])),
                        aligned_pole_median=float(np.median(f["depth"][f["mask"]]))))
(directory / "manifest.json").write_text(json.dumps(dict(
    scale="model-native relative, per-view camera coordinates",
    gpu=torch.cuda.get_device_name(),frames=records),indent=2))
