"""Run joint VGGT-Omega inference on eight orbit views of Blender LEGO."""
import argparse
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

PROJECT=Path("/home/hlee221212/works/gradresearch/vggt_sam_tag")
ROOT=Path(__file__).resolve().parents[1]
INDICES=(0,12,25,37,50,62,75,87)
SIZE=(384,384)

def main(out,indices,size):
    source=ROOT/"data/D015-nerf-synthetic-lego-001"
    rows=[];images=[]
    for idx in indices:
        idx=int(idx)
        path=source/f"r_{idx}.png"
        image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        assert image is not None and image.shape==(800,800,4)
        rgba=cv2.cvtColor(image,cv2.COLOR_BGRA2RGBA)
        alpha=rgba[...,3:4].astype(np.float32)/255
        rgb=np.rint(rgba[...,:3]*alpha+255*(1-alpha)).astype(np.uint8)
        rgb=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
        images.append(rgb)
        rows.append(dict(index=idx,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rgb=np.stack(images)
    sys.path.insert(0,str(PROJECT/"third_party/vggt-omega"))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera
    checkpoint=PROJECT/"models/vggt_omega/vggt_omega_1b_512.pt"
    model=VGGTOmega().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True))
    model.cuda()
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        pred=model(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255)
        ext,k=encoding_to_camera(pred["pose_enc"],pred["images"].shape[-2:])
    depth=pred["depth"][0,...,0].float().cpu().numpy()
    confidence=pred["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
    ext=ext[0].float().cpu().numpy();k=k[0].float().cpu().numpy()
    assert depth.shape==(len(indices),*size[::-1]) and np.isfinite(depth).all() and (depth>0).all()
    np.savez_compressed(out/"predictions.npz",rgb=rgb,depth=depth,confidence=confidence,
                        intrinsics=k,extrinsics=ext,indices=indices)
    h,w=depth.shape[1:];clouds=[]
    for z,kk,pose in zip(depth,k,ext):
        y,x=np.indices((h,w));rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(kk).T
        camera=rays*z[...,None]
        world=(camera-pose[:,3])@np.linalg.inv(pose[:,:3]).T
        clouds.append(world.reshape(-1,3))
    world=np.concatenate(clouds);colors=rgb.reshape(-1,3)
    dtype=np.dtype([(s,"<f4") for s in "xyz"]+[(s,"u1") for s in ("red","green","blue")])
    vertices=np.empty(len(world),dtype=dtype)
    for i,s in enumerate("xyz"):vertices[s]=world[:,i]
    for i,s in enumerate(("red","green","blue")):vertices[s]=colors[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
        "property uchar green\nproperty uchar blue\nend_header\n").encode()
    with (out/f"lego_joint{len(indices)}.ply").open("xb") as f:f.write(header);vertices.tofile(f)
    fig,axes=plt.subplots(4,4,figsize=(14,14))
    for i,idx in enumerate(indices):
        axes[i//2, (i%2)*2].imshow(rgb[i]);axes[i//2,(i%2)*2].set_title(f"Input view {idx}")
        axes[i//2,(i%2)*2+1].imshow(depth[i],cmap="turbo");axes[i//2,(i%2)*2+1].set_title(f"Depth {idx}")
        for ax in axes[i//2,(i%2)*2:(i%2)*2+2]:ax.axis("off")
    fig.tight_layout();fig.savefig(out/"orbit_inputs_depth.png",dpi=130);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(9,16))
    for i,idx in enumerate(indices):
        im=axes[i//2,i%2].imshow(confidence[i],cmap="viridis")
        axes[i//2,i%2].set_title(f"Confidence {idx}");axes[i//2,i%2].axis("off")
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65);fig.savefig(out/"orbit_confidence.png",dpi=130);plt.close(fig)
    with checkpoint.open("rb") as f:ckpt_sha=hashlib.file_digest(f,"sha256").hexdigest()
    manifest=dict(code="D016",status="completed",dataset="NeRF Synthetic Blender LEGO",synthetic=True,
        capture="fixed centered object; synthetic camera orbit, not physical turntable",indices=indices.tolist(),
        input_size=size,alpha_composite="white",checkpoint_sha256=ckpt_sha,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),inference="all eight views jointly",
        vertex_count=len(vertices),elapsed_seconds=time.monotonic()-start,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,source_images=rows,
        scale="VGGT-Omega model-relative; no metric alignment")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--indices",nargs="+",type=int,default=INDICES)
    parser.add_argument("--size",type=int,default=384)
    args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    main(out,np.asarray(args.indices), (args.size,args.size))
