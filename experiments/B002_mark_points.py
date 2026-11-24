"""Color B002 selected pixels yellow and actually snapped pixels red for ai_001_001."""
import json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from B002_depth_snap import candidates,DT
SRC=ROOT/'results/B001-inputs-001/ai_001_001'
OUT=ROOT/'results/B002-marked-001/ai_001_001'
H,W=384,512

def write(path,xyz,rgb):
    pts=np.empty(H*W,DT)
    for i,c in enumerate('xyz'):pts[c]=xyz[...,i].ravel()
    for i,c in enumerate(('red','green','blue')):pts[c]=rgb[...,i].ravel()
    header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    with path.open('wb') as f:f.write(header);pts.tofile(f)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(SRC/'predictions.npz') as d: rgb=d['rgb'];depth=d['depth'].astype(np.float32);K=d['intrinsics'];ext=d['extrinsics']
    frames=json.loads((SRC/'manifest.json').read_text())['frames']; scale=float(json.load(open(ROOT/'results/B002-depth-snap-001/manifest.json'))['scenes']['ai_001_001']['scale']);depth*=scale
    result={'scene':'ai_001_001','threshold':0.03,'near_fraction':0.7,'frames':[]}
    for fi in range(4):
        panels=[rgb[fi]]; titles=['RGB']
        y,x=np.indices((H,W));ray=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(K[fi]).T
        for k in (3,5):
            pad=k//2;p=np.pad(depth[fi],pad,mode='edge'); vals=np.stack([p[dy:dy+H,dx:dx+W] for dy in range(k) for dx in range(k)],-1)
            local=(vals.max(-1)-vals.min(-1))/np.maximum(np.abs(depth[fi]),1e-6)
            selected=local>.03
            near,far,move=candidates(depth[fi],k,.03)
            cut=near+.7*(far-near);new=depth[fi].copy();new[move]=np.where(depth[fi][move]<=cut[move],near[move],far[move])
            moved=move&(np.abs(new-depth[fi])>1e-7)
            colors=rgb[fi].copy();colors[selected]=[255,220,0];colors[moved]=[255,0,0]
            xyz=(ray*new[...,None]-ext[fi,:,3])@np.linalg.inv(ext[fi,:,:3]).T
            write(OUT/f'frame_{fi:02}_k{k}_marked.ply',xyz,colors)
            vis=rgb[fi].copy();vis[selected]=[255,220,0];vis[moved]=[255,0,0]
            panels.append(vis);titles.append(f'{k}x{k}: selected yellow, moved red')
            result['frames'].append({'frame':int(frames[fi]['frame']),'kernel':k,'selected_pixels':int(selected.sum()),'moved_pixels':int(moved.sum()),'selected_fraction':float(selected.mean()),'moved_fraction':float(moved.mean())})
        canvas=Image.new('RGB',(W*3,H+24),'white');draw=ImageDraw.Draw(canvas)
        for j,(im,title) in enumerate(zip(panels,titles)):canvas.paste(Image.fromarray(im),(j*W,24));draw.text((j*W+4,4),title,fill='black')
        canvas.save(OUT/f'frame_{fi:02}_marked.jpg',quality=94)
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
