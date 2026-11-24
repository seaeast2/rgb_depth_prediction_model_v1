"""Run joint VGGT-Omega inference on four orbit views of the Blender LEGO sample."""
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
from PIL import Image, ImageDraw

PROJECT = Path("/home/hlee221212/works/gradresearch/vggt_sam_tag")
ROOT = Path(__file__).resolve().parents[1]
INDICES = (0, 25, 50, 75)
SIZE = (512, 512)


def main(out):
    source = ROOT / "data/D015-nerf-synthetic-lego-001"
    rows, images, source_hashes = [], [], []
    for idx in INDICES:
        path = source / f"r_{idx}.png"
        image = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        assert image is not None and image.shape == (800,800,4)
        rgba = cv2.cvtColor(image,cv2.COLOR_BGRA2RGBA)
        alpha = rgba[...,3:4].astype(np.float32)/255
        rgb = np.rint(rgba[...,:3]*alpha + 255*(1-alpha)).astype(np.uint8)
        rgb = cv2.resize(rgb,SIZE,interpolation=cv2.INTER_AREA)
        images.append(rgb)
        source_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(dict(index=idx,path=str(path),sha256=source_hashes[-1]))
    rgb = np.stack(images)
    sys.path.insert(0,str(PROJECT/"third_party/vggt-omega"))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera

    checkpoint = PROJECT/"models/vggt_omega/vggt_omega_1b_512.pt"
    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True))
    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        pred=model(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255)
        ext,k=encoding_to_camera(pred["pose_enc"],pred["images"].shape[-2:])
    depth=pred["depth"][0,...,0].float().cpu().numpy()
    confidence=pred["depth_conf"][0].float().cpu().numpy().reshape(depth.shape)
    ext=ext[0].float().cpu().numpy()
    k=k[0].float().cpu().numpy()
    assert depth.shape==(4,*SIZE[::-1]) and np.isfinite(depth).all() and (depth>0).all()
    np.savez_compressed(out/"predictions.npz",rgb=rgb,depth=depth,confidence=confidence,
                        intrinsics=k,extrinsics=ext,indices=INDICES)
    h,w=depth.shape[1:]
    clouds=[]
    for z,kk,pose in zip(depth,k,ext):
        y,x=np.indices((h,w))
        rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(kk).T
        camera=rays*z[...,None]
        world=(camera-pose[:,3])@np.linalg.inv(pose[:,:3]).T
        clouds.append(world.reshape(-1,3))
    world=np.concatenate(clouds)
    colors=rgb.reshape(-1,3)
    dtype=np.dtype([(s,"<f4") for s in "xyz"]+[(s,"u1") for s in ("red","green","blue")])
    vertices=np.empty(len(world),dtype=dtype)
    for i,s in enumerate("xyz"): vertices[s]=world[:,i]
    for i,s in enumerate(("red","green","blue")): vertices[s]=colors[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with (out/"lego_joint4.ply").open("xb") as f: f.write(header);vertices.tofile(f)

    fig,axes=plt.subplots(4,3,figsize=(12,12))
    for i,idx in enumerate(INDICES):
        axes[i,0].imshow(rgb[i]);axes[i,0].set_title(f"Input view {idx}")
        axes[i,1].imshow(depth[i],cmap="turbo");axes[i,1].set_title("VGGT-Omega depth")
        axes[i,2].imshow(confidence[i],cmap="viridis");axes[i,2].set_title("Confidence")
        for ax in axes[i]: ax.axis("off")
    fig.tight_layout();fig.savefig(out/"input_depth_confidence.png",dpi=130);plt.close(fig)

    # Use the predicted poses to view the fused cloud from a frontal and side camera.
    from D006_joint_view_comparison import render
    front=ext[0].copy()
    views=[front]
    side=front.copy()
    side[:,3]+=np.array([-.12,0,.02],np.float32)
    views.append(side)
    canvas=Image.new("RGB",(w*2,h*2+44),"white")
    draw=ImageDraw.Draw(canvas)
    for j,pose in enumerate(views):
        image=render(world,colors,k[0],pose,(h,w))
        x,y=(j%2)*w,(j//2)*(h+22)
        draw.text((x+5,y+4),("Predicted view 0","Side offset")[j],fill="black")
        canvas.paste(Image.fromarray(image),(x,y+22))
    canvas.save(out/"flying_points_preview.png")
    for i,(idx,z,conf,pose,kk) in enumerate(zip(INDICES,depth,confidence,ext,k)):
        np.savez_compressed(out/f"view_{idx:02d}.npz",depth=z,confidence=conf,pose=pose,intrinsics=kk,rgb=rgb[i])
    with checkpoint.open("rb") as f: ckpt_sha=hashlib.file_digest(f,"sha256").hexdigest()
    manifest=dict(code="D015",status="completed",dataset="NeRF Synthetic Blender LEGO",synthetic=True,
        capture="camera orbit around fixed centered object, not a physical turntable",indices=INDICES,
        input_size=SIZE,alpha_composite="white",checkpoint_sha256=ckpt_sha,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),inference="four views jointly",
        vertex_count=len(vertices),elapsed_seconds=time.monotonic()-start,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        source_images=rows,scale="VGGT-Omega model-relative; no metric alignment")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    output=Path(sys.argv[1])
    output.mkdir(parents=True,exist_ok=False)
    main(output)
