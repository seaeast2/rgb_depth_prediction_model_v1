"""Create foreground-filtered PLY and orbit artifact comparison views."""
import cv2
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

from D006_joint_view_comparison import render


def write_cloud(path,points,colors):
    dtype=np.dtype([(s,"<f4") for s in "xyz"]+[(s,"u1") for s in ("red","green","blue")])
    a=np.empty(len(points),dtype=dtype)
    for i,s in enumerate("xyz"):a[s]=points[:,i]
    for i,s in enumerate(("red","green","blue")):a[s]=colors[:,i]
    header=("ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with path.open("xb") as f:f.write(header);a.tofile(f)


def main(directory):
    with np.load(directory/"predictions.npz") as d:
        rgb,depth,k,ext,indices=(d[n] for n in ("rgb","depth","intrinsics","extrinsics","indices"))
    masks=[]
    for idx in indices:
        rgba=cv2.imread(f"data/D015-nerf-synthetic-lego-001/r_{idx}.png",cv2.IMREAD_UNCHANGED)
        alpha=cv2.resize(rgba[...,3],(depth.shape[2],depth.shape[1]),interpolation=cv2.INTER_AREA)
        masks.append(alpha>127)
    masks=np.stack(masks)
    h,w=depth.shape[1:]; xyz=[]
    for z,kk,pose in zip(depth,k,ext):
        y,x=np.indices((h,w));rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(kk).T
        camera=rays*z[...,None]
        xyz.append(((camera-pose[:,3])@np.linalg.inv(pose[:,:3]).T).reshape(-1,3))
    xyz=np.stack(xyz).reshape(len(indices),h,w,3)
    world=xyz.reshape(-1,3);colors=rgb.reshape(-1,3);keep=masks.ravel()
    write_cloud(directory/"lego_foreground_alpha_only.ply",world[keep],colors[keep])
    cam0=ext[0].copy()
    shift=np.linalg.inv(cam0[:,:3])@np.array([-.10,0,0],np.float32)
    side=cam0.copy();side[:,3]-=cam0[:,:3]@shift
    panels=[
        ("All points | view 0",world,colors,cam0),
        ("Foreground only | view 0",world[keep],colors[keep],cam0),
        ("Foreground only | side view",world[keep],colors[keep],side),
        (f"Foreground only | view {len(ext)//2}",world[keep],colors[keep],ext[len(ext)//2]),
    ]
    canvas=Image.new("RGB",(2*w,2*(h+25)),"white");draw=ImageDraw.Draw(canvas)
    for i,(title,points,col,pose) in enumerate(panels):
        image=render(points,col,k[0],pose,(h,w))
        x=(i%2)*w;y=(i//2)*(h+25)
        draw.text((x+5,y+5),title,fill="black")
        canvas.paste(Image.fromarray(image),(x,y+25))
    canvas.save(directory/"flying_points_preview.png")
    canvas=Image.new("RGB",(w*2,(h+22)*((len(indices)+1)//2)),"white");draw=ImageDraw.Draw(canvas)
    for i,idx in enumerate(indices):
        original=cv2.imread(f"data/D015-nerf-synthetic-lego-001/r_{idx}.png",cv2.IMREAD_UNCHANGED)
        original=cv2.cvtColor(original,cv2.COLOR_BGRA2RGBA)
        draw.text((5,i*(h+22)+3),f"Orbit view {idx}",fill="black")
        canvas.paste(Image.fromarray(rgb[i]),(0,i*(h+22)+22))
        mask=np.repeat(masks[i][...,None],3,axis=2).astype(np.uint8)*255
        canvas.paste(Image.fromarray(mask),(w,i*(h+22)+22))
    canvas.save(directory/"orbit_foreground_masks.png")
    record=json.loads((directory/"manifest.json").read_text())
    record["foreground_point_count"]=int(keep.sum())
    record["foreground_mask"]="source RGBA alpha > 0.5 at 384x384, visualization only"
    (directory/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
