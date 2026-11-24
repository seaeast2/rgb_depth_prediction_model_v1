"""Run VGGT-Omega on the actual front-facing Blender LEGO orbit view 65."""
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT=Path("/home/hlee221212/works/gradresearch/vggt_sam_tag")
ROOT=Path(__file__).resolve().parents[1]
INDEX=65
SIZE=(384,384)


def write_ply(path,xyz,rgb):
    values=np.empty(len(xyz),dtype=np.dtype([(s,"<f4") for s in "xyz"]+[(s,"u1") for s in ("red","green","blue")]))
    for i,s in enumerate("xyz"): values[s]=xyz[:,i]
    for i,s in enumerate(("red","green","blue")): values[s]=rgb[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"+f"element vertex {len(values)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
        "property uchar green\nproperty uchar blue\nend_header\n").encode()
    with path.open("xb") as f:f.write(header);values.tofile(f)


def main(out):
    source=ROOT/"data/D015-nerf-synthetic-lego-001/r_65.png"
    rgba=cv2.imread(str(source),cv2.IMREAD_UNCHANGED)
    rgba=cv2.cvtColor(rgba,cv2.COLOR_BGRA2RGBA)
    alpha=rgba[...,3:4].astype(np.float32)/255
    rgb=np.rint(rgba[...,:3]*alpha+255*(1-alpha)).astype(np.uint8)
    rgb=cv2.resize(rgb,SIZE,interpolation=cv2.INTER_AREA)
    mask=cv2.resize(rgba[...,3],SIZE,interpolation=cv2.INTER_AREA)>127
    sys.path.insert(0,str(PROJECT/"third_party/vggt-omega"))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera
    checkpoint=PROJECT/"models/vggt_omega/vggt_omega_1b_512.pt"
    model=VGGTOmega().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True))
    model.cuda();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        prediction=model(torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255)
        ext,k=encoding_to_camera(prediction["pose_enc"],prediction["images"].shape[-2:])
    depth=prediction["depth"][0,0,...,0].float().cpu().numpy()
    confidence=prediction["depth_conf"][0,0].float().cpu().numpy()
    ext=ext[0,0].float().cpu().numpy();k=k[0,0].float().cpu().numpy()
    h,w=depth.shape
    y,x=np.indices((h,w));rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(k).T
    xyz=rays*depth[...,None]
    write_ply(out/"lego_front65_camera.ply",xyz.reshape(-1,3),rgb.reshape(-1,3))
    write_ply(out/"lego_front65_foreground.ply",xyz[mask],rgb[mask])
    np.savez_compressed(out/"front65_prediction.npz",rgb=rgb,depth=depth,confidence=confidence,
        intrinsics=k,extrinsics=ext,foreground=mask,index=INDEX)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    axes[0].imshow(rgb);axes[0].set_title("Actual front input, view 65")
    z=axes[1].imshow(depth,cmap="turbo");axes[1].set_title("VGGT-Omega depth")
    fig.colorbar(z,ax=axes[1],shrink=.75)
    c=axes[2].imshow(confidence,cmap="viridis");axes[2].set_title("Confidence")
    fig.colorbar(c,ax=axes[2],shrink=.75)
    for ax in axes:ax.axis("off")
    fig.tight_layout();fig.savefig(out/"front65_depth_confidence.png",dpi=150);plt.close(fig)
    with checkpoint.open("rb") as f:ckpt=hashlib.file_digest(f,"sha256").hexdigest()
    manifest=dict(code="D016",status="completed",sample="NeRF Synthetic Blender LEGO",
        view_index=INDEX,view_direction="front; bucket interior faces camera",
        synthetic=True,input_size=SIZE,alpha_composite="white",gpu=torch.cuda.get_device_name(),
        checkpoint_sha256=ckpt,vertices=int(depth.size),foreground_vertices=int(mask.sum()),
        elapsed_seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        coordinates="single-view camera frame, VGGT-Omega relative scale")
    (out/"front65_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);main(out)
