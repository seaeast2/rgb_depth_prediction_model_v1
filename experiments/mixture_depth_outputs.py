"""Render saved test predictions and export camera-space PLY point clouds."""
import json, struct, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(sys.argv[1]); RUN=ROOT/"run"; DATA=Path("results/dino-depth-probe-001/data")
MANIFEST=json.loads((DATA/"manifest.json").read_text())
INTRINSICS=dict(fx=886.81,fy=886.81,cx=512.,cy=384.)
def ply(path,xyz,rgb):
 header=("ply\nformat binary_little_endian 1.0\n"
 f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
 dtype=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1")])
 v=np.empty(len(xyz),dtype=dtype)
 for i,k in enumerate(("x","y","z")):v[k]=xyz[:,i]
 for i,k in enumerate(("red","green","blue")):v[k]=rgb[:,i]
 with path.open("wb") as f:f.write(header);v.tofile(f)
 assert path.stat().st_size==len(header)+v.nbytes
def main():
 out=RUN/"artifacts";out.mkdir(exist_ok=True)
 methods=("E1","E2","E3","E4")
 rows=[]
 # Report E3 all three seeds, E4 is a decoding ablation of E3 seed 17.
 for method in methods[:3]:
  vals=[]
  for seed in (17,29,43):
   d=json.loads((RUN/f"{method}-seed{seed}/metrics.json").read_text())
   vals.extend(d["frames"])
  rows.append(dict(method=method,abs_rel=np.mean([x["abs_rel"] for x in vals]),
                   mae_m=np.mean([x["mae"] for x in vals]),edge_mae_m=np.mean([x["edge_mae"] for x in vals]),
                   interior_mae_m=np.mean([x["interior_mae"] for x in vals]),
                   midpoint_rate=np.mean([x["midpoint_rate"] for x in vals]),
                   surface_assignment=np.mean([x["surface_assignment"] for x in vals])))
 summary=json.loads((RUN/"summary.json").read_text())
 d=next((x for x in summary if x["method"]=="E4"),None)
 if d: rows.append(dict(method="E4",**{k:np.mean([x[k] for x in d["frames"]]) for k in ("abs_rel","mae","edge_mae","interior_mae","midpoint_rate","surface_assignment")}))
 (out/"aggregate.json").write_text(json.dumps(dict(intrinsics=INTRINSICS,metrics=rows),indent=2)+"\n")
 for m in methods:
  pred_dir=RUN/f"{m}-seed17/predictions"
  fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
  for col,row in enumerate(MANIFEST[-8:]):
   fname=f"{row['scene']}-{row['frame']:04}.npz"
   import cv2
   rgb=cv2.cvtColor(cv2.imread(str(DATA/row["rgb"]["path"])),cv2.COLOR_BGR2RGB)
   gt=np.load(DATA/row["depth"]["path"])["data"].squeeze()
   p=np.load(pred_dir/fname); depth=p["pred"]; valid=p["valid"]; edge=p["edge"]
   ax=axes[0,col%4] if col<4 else axes[1,col%4]
   # One compact panel per method, top RGB, bottom depth prediction.
   ax.imshow(depth,cmap="turbo_r",vmin=np.percentile(gt[valid],2),vmax=np.percentile(gt[valid],98))
   ax.set_title(f"{row['scene']} f{row['frame']}")
   ax.axis("off")
   if col==0: ax.set_ylabel(m)
  fig.suptitle(f"{m} predicted depth (seed 17), common GT percentile range")
  fig.savefig(out/f"{m}-depth.png",dpi=130);plt.close(fig)
  for row in MANIFEST[-8:]:
   fname=f"{row['scene']}-{row['frame']:04}.npz";p=np.load(pred_dir/fname)
   depth=p["pred"];mask=p["valid"];h,w=depth.shape
   y,x=np.indices((h,w)); fx=INTRINSICS["fx"];fy=INTRINSICS["fy"]
   xyz=np.stack(((x-INTRINSICS["cx"])*depth/fx,(y-INTRINSICS["cy"])*depth/fy,depth),-1)
   rgb=cv2.cvtColor(cv2.imread(str(DATA/row["rgb"]["path"])),cv2.COLOR_BGR2RGB)
   name=f"{m}-{row['scene']}-{row['frame']:04}.ply"
   ply(out/name,xyz[mask],rgb[mask])
 (out/"README.txt").write_text("Hypersim camera-space PLY. Intrinsics use the dataset-wide 886.81 px focal estimate and 1024x768 principal point. Relative comparisons are valid; verify per-image calibration before metric geometric claims.\n")
if __name__=="__main__":main()
