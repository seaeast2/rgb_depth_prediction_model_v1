"""B001 depth-edge deletion baseline, GT evaluation, and review images."""
import csv, json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'results/B001-inputs-001'
OUT=ROOT/'results/B001-baselines-001'
H,W=384,512
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])

def write_ply(path, points):
    header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    with path.open('wb') as f: f.write(header); points.tofile(f)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    allrows=[]; manifest={'code':'B001','input':'B001-inputs-001','filter':'3x3 local max-min / center depth, edge replicate padding, depth only','scale':'per-scene median GT/prediction on first frame away from GT edges; frame 0 excluded from metric','scenes':{}}
    for scene in sorted(p.name for p in INPUT.iterdir() if p.is_dir() and p.name.startswith('ai_')):
        src=INPUT/scene
        with np.load(src/'predictions.npz') as a: rgb=a['rgb']; pred=a['depth'].astype(np.float32); K=a['intrinsics']; ext=a['extrinsics']
        rows=json.loads((src/'manifest.json').read_text())['frames']
        gt=[]
        for r in rows:
            depfile=INPUT/'data'/r['depth']['path']
            with np.load(depfile) as d: z=np.squeeze(d['data']).astype(np.float32)
            gt.append(cv2.resize(z,(W,H),interpolation=cv2.INTER_NEAREST))
        gt=np.stack(gt); valid=np.isfinite(gt)&(gt>=.1)&(gt<=80)&np.isfinite(pred)&(pred>0)
        # GT discontinuity mask at prediction resolution, expanded one pixel.
        edge=np.zeros_like(valid)
        for a,b,va,vb,sa,sb in ((gt[:,:,:-1],gt[:,:,1:],valid[:,:,:-1],valid[:,:,1:],(slice(None),slice(None),slice(None,-1)),(slice(None),slice(None),slice(1,None))), (gt[:,:-1,:],gt[:,1:,:],valid[:,:-1,:],valid[:,1:,:],(slice(None),slice(None,-1),slice(None)),(slice(None),slice(1,None),slice(None)))):
            q=va&vb&(np.maximum(a,b)>1.05*np.minimum(a,b)); edge[sa]|=q; edge[sb]|=q
        edge=np.stack([cv2.dilate(e.astype(np.uint8),np.ones((3,3),np.uint8))>0 for e in edge])
        scale_mask=valid[0]&~edge[0]
        scale=float(np.median(gt[0][scale_mask]/pred[0][scale_mask]))
        pred*=scale
        sh=np.ones((3,3),np.uint8)
        jump=np.stack([(cv2.dilate(z,sh,borderType=cv2.BORDER_REPLICATE)-cv2.erode(z,sh,borderType=cv2.BORDER_REPLICATE))/np.maximum(np.abs(z),1e-6) for z in pred])
        scene_dir=OUT/scene; scene_dir.mkdir(exist_ok=True)
        scene_meta={'scale':scale,'frames':[]}
        for i in range(len(gt)):
            h,w=H,W; y,x=np.indices((h,w)); ray=np.stack([x,y,np.ones_like(x)],-1)
            cam=(ray@np.linalg.inv(K[i]).T)*pred[i,...,None]
            world=(cam-ext[i,:,3])@np.linalg.inv(ext[i,:,:3]).T
            pts=np.empty(h*w,DT)
            for j,c in enumerate('xyz'): pts[c]=world[...,j].ravel()
            for j,c in enumerate(('red','green','blue')): pts[c]=rgb[i,...,j].ravel()
            masks={'raw':np.ones((h,w),bool),'edge_3x3_3pct':jump[i]<=.03,'edge_3x3_5pct':jump[i]<=.05}
            row={'scene':scene,'frame':int(rows[i]['frame']),'scale':scale}
            for name,keep in masks.items():
                write_ply(scene_dir/f'frame_{i:02}_{name}.ply',pts[keep.ravel()])
                m=valid[i]&keep
                row[name+'_retained_fraction']=float(keep.mean())
                row[name+'_mae_all_m']=float(np.abs(pred[i][m]-gt[i][m]).mean()) if m.any() else None
                bm=m&edge[i]
                row[name+'_mae_boundary_m']=float(np.abs(pred[i][bm]-gt[i][bm]).mean()) if bm.any() else None
            row['boundary_pixel_coverage_3pct']=float((valid[i]&edge[i]&masks['edge_3x3_3pct']).sum()/max(1,(valid[i]&edge[i]).sum()))
            row['boundary_pixel_coverage_5pct']=float((valid[i]&edge[i]&masks['edge_3x3_5pct']).sum()/max(1,(valid[i]&edge[i]).sum()))
            scene_meta['frames'].append(row); allrows.append(row)
            # RGB, GT depth, raw depth and both filters, one compact per-frame review image.
            gt_vis=np.nan_to_num(gt[i],nan=0.0,posinf=0.0,neginf=0.0)
            pred_vis=np.nan_to_num(pred[i],nan=0.0,posinf=0.0,neginf=0.0)
            panels=[rgb[i],cv2.applyColorMap((np.clip(gt_vis,0,30)/30*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.applyColorMap((np.clip(pred_vis,0,30)/30*255).astype(np.uint8),cv2.COLORMAP_TURBO)]
            for threshold in (.03,.05):
                vis=rgb[i].copy(); vis[jump[i]>threshold]=[255,40,20]; panels.append(vis)
            canvas=Image.new('RGB',(W*5,H+24),'white'); d=ImageDraw.Draw(canvas)
            for j,(im,title) in enumerate(zip(panels,['RGB','GT depth','VGGT raw depth','removed 3% (orange)','removed 5% (orange)'])):
                canvas.paste(Image.fromarray(im),(j*W,24)); d.text((j*W+4,4),title,fill='black')
            canvas.save(scene_dir/f'frame_{i:02}_comparison.jpg',quality=92)
        manifest['scenes'][scene]=scene_meta
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0])); writer.writeheader(); writer.writerows(allrows)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Summary on evaluation frames only, equal weighting by scene-frame.
    evalrows=[r for r in allrows if r['frame']!=0]
    keys=[k for k in evalrows[0] if k.endswith('_mae_all_m') or k.endswith('_mae_boundary_m') or k.endswith('_retained_fraction') or k.startswith('boundary_pixel_coverage')]
    summary={k:float(np.mean([r[k] for r in evalrows if r[k] is not None])) for k in keys}
    (OUT/'summary.json').write_text(json.dumps({'evaluation_frames':len(evalrows),'metrics_equal_frame_mean':summary},indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
