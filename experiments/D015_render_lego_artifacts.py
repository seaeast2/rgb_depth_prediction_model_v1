"""Render the orbit reconstruction with and without the source transparency mask."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from D006_joint_view_comparison import render


def write_cloud(path, points, colors):
    dtype=np.dtype([(s,"<f4") for s in "xyz"]+[(s,"u1") for s in ("red","green","blue")])
    values=np.empty(len(points),dtype=dtype)
    for i,s in enumerate("xyz"): values[s]=points[:,i]
    for i,s in enumerate(("red","green","blue")): values[s]=colors[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(values)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with path.open("xb") as f: f.write(header);values.tofile(f)


def main(directory):
    with np.load(directory/"predictions.npz") as d:
        rgb,depth,k,ext,idx=d["rgb"],d["depth"],d["intrinsics"],d["extrinsics"],d["indices"]
    masks=[]
    for frame in idx:
        rgba=cv2.imread(f"data/D015-nerf-synthetic-lego-001/r_{frame}.png",cv2.IMREAD_UNCHANGED)
        alpha=cv2.resize(rgba[...,3],(512,512),interpolation=cv2.INTER_AREA)
        masks.append(alpha>127)
    masks=np.stack(masks)
    h,w=depth.shape[1:]
    xyz=[]
    for z,kk,pose in zip(depth,k,ext):
        y,x=np.indices((h,w));rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(kk).T
        cam=rays*z[...,None]
        xyz.append(((cam-pose[:,3])@np.linalg.inv(pose[:,:3]).T).reshape(-1,3))
    xyz=np.stack(xyz).reshape(4,h,w,3)
    world=xyz.reshape(-1,3);colors=rgb.reshape(-1,3)
    keep=masks.ravel()
    write_cloud(directory/"lego_foreground_only.ply",world[keep],colors[keep])
    cam0=ext[0].copy()
    center=np.median(xyz[masks],axis=0)
    side=cam0.copy()
    # Small camera translation along the model camera's horizontal direction.
    shift=np.linalg.inv(cam0[:,:3])@np.array([-.10,0,0],np.float32)
    side[:,3] -= cam0[:,:3]@shift
    panels=[("All points | view 0",world,colors,cam0),
            ("Foreground only | view 0",world[keep],colors[keep],cam0),
            ("Foreground only | side view",world[keep],colors[keep],side)]
    canvas=Image.new("RGB",(2*w,2*(h+25)),"white");draw=ImageDraw.Draw(canvas)
    for i,(title,pts,col,pose) in enumerate(panels):
        im=render(pts,col,k[0],pose,(h,w))
        x=(i%2)*w;y=(i//2)*(h+25)
        draw.text((x+5,y+5),title,fill="black")
        canvas.paste(Image.fromarray(im),(x,y+25))
    canvas.save(directory/"flying_points_preview.png")
    Image.fromarray(masks[0].astype(np.uint8)*255).save(directory/"foreground_mask_view0.png")
    manifest=json.loads((directory/"manifest.json").read_text())
    manifest["foreground_point_count"]=int(keep.sum())
    manifest["foreground_mask"]="downsampled original RGBA alpha > 0.5, visualization only"
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
