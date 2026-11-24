"""Fair B002/B003/B004 comparison using one frozen B002 target mask."""
import csv,json,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
from B002_depth_snap import candidates,DT
INPUT=ROOT/'results/B001-inputs-001'; H,W=384,512; SCENE='ai_001_001'; KERNEL=5; THRESH=.03; FRAC=.7

def write(path,xyz,rgb):
    pts=np.empty(H*W,DT)
    for j,c in enumerate('xyz'):pts[c]=xyz[...,j].ravel()
    for j,c in enumerate(('red','green','blue')):pts[c]=rgb[...,j].ravel()
    head=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    with path.open('wb') as f:f.write(head);pts.tofile(f)

def edge_mask(gt,valid):
    e=np.zeros_like(valid);q=valid[:,:-1]&valid[:,1:]&(np.maximum(gt[:,:-1],gt[:,1:])>1.05*np.minimum(gt[:,:-1],gt[:,1:]));e[:,:-1]|=q;e[:,1:]|=q
    q=valid[:-1,:]&valid[1:,:]&(np.maximum(gt[:-1,:],gt[1:,:])>1.05*np.minimum(gt[:-1,:],gt[1:,:]));e[:-1,:]|=q;e[1:,:]|=q
    return cv2.dilate(e.astype('uint8'),np.ones((3,3),np.uint8))>0

def groups(depth,k):
    pad=k//2;p=np.pad(depth,pad,mode='edge');vv=[];labs=[]
    for dy in range(k):
      for dx in range(k):
       if dy==pad and dx==pad:continue
       vv.append(p[dy:dy+H,dx:dx+W])
    v=np.stack(vv,-1);s=np.sort(v,-1);gap=np.diff(s,axis=-1);cut=gap.argmax(-1);order=np.argsort(v,-1);n=v.shape[-1]
    # rank labels mapped back to original neighborhood slots
    rank=np.empty_like(order);np.put_along_axis(rank,order,np.broadcast_to(np.arange(n),order.shape),axis=-1)
    near=np.nanmedian(np.where(rank<=cut[...,None],v,np.nan),axis=-1);far=np.nanmedian(np.where(rank>cut[...,None],v,np.nan),axis=-1)
    is_near=rank<=cut[...,None]
    return near,far,is_near

def main():
    outputs={m:ROOT/f'results/{m}-002/{SCENE}' for m in ('B002-frozen-target','B003-rgb-assignment','B004-gt-oracle')}
    for d in outputs.values():d.mkdir(parents=True,exist_ok=True)
    src=INPUT/SCENE
    with np.load(src/'predictions.npz') as z:rgb=z['rgb'];raw=z['depth'].astype(np.float32);Ks=z['intrinsics'];exts=z['extrinsics']
    frames=json.loads((src/'manifest.json').read_text())['frames'];gts=[]
    for f in frames:
      with np.load(INPUT/'data'/f['depth']['path']) as z:gt=np.squeeze(z['data']).astype(np.float32)
      gts.append(cv2.resize(gt,(W,H),interpolation=cv2.INTER_NEAREST))
    gts=np.stack(gts);valids=np.isfinite(gts)&(gts>=.1)&(gts<=80)&np.isfinite(raw)&(raw>0)
    e0=edge_mask(gts[0],valids[0]);scale=float(np.median(gts[0][valids[0]&~e0]/raw[0][valids[0]&~e0]));depth=raw*scale
    rows=[];manifest={'scene':SCENE,'frames':[x['frame'] for x in frames],'shared_target_rule':{'kernel':KERNEL,'relative_range':THRESH,'split_fraction':FRAC,'candidate_mask':'exact output of B002_depth_snap.candidates on scaled depth'},'methods':{}}
    for fi in range(4):
      gt=gts[fi];valid=valids[fi];e=edge_mask(gt,valid);near,far,target=candidates(depth[fi],KERNEL,THRESH)
      _,_,neighbor_near=groups(depth[fi],KERNEL);lab=cv2.cvtColor(rgb[fi],cv2.COLOR_RGB2LAB).astype(np.float32);p=np.pad(lab,((KERNEL//2,KERNEL//2),(KERNEL//2,KERNEL//2),(0,0)),mode='edge');colors=[]
      for dy in range(KERNEL):
       for dx in range(KERNEL):
        if dy==KERNEL//2 and dx==KERNEL//2:continue
        colors.append(p[dy:dy+H,dx:dx+W])
      colors=np.stack(colors,-2);cnear=np.nanmedian(np.where(neighbor_near[...,None],colors,np.nan),axis=-2);cfar=np.nanmedian(np.where((~neighbor_near)[...,None],colors,np.nan),axis=-2)
      rgb_near=np.linalg.norm(lab-cnear,axis=-1)<=np.linalg.norm(lab-cfar,axis=-1)
      methods={}
      for name in outputs:
        out=depth[fi].copy()
        if name=='B002-frozen-target':choose_near=depth[fi]<=near+FRAC*(far-near);actual=target.copy()
        elif name=='B003-rgb-assignment':choose_near=rgb_near;actual=target.copy()
        else:
          choose_near=np.abs(near-gt)<=np.abs(far-gt);best=np.where(choose_near,near,far);actual=target&(np.abs(best-gt)<np.abs(depth[fi]-gt))
        assigned=np.where(choose_near,near,far);out[actual]=assigned[actual];changed=actual&(np.abs(out-depth[fi])>1e-7)
        rays=np.stack(np.indices((H,W))[::-1]+[np.zeros((H,W),dtype=int)],-1) if False else None
        y,x=np.indices((H,W));ray=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(Ks[fi]).T;xyz=(ray*out[...,None]-exts[fi,:,3])@np.linalg.inv(exts[fi,:,:3]).T
        write(outputs[name]/f'frame_{fi:02}_depth.ply',xyz,rgb[fi])
        marked=rgb[fi].copy();marked[target]=[255,220,0];marked[changed]=[255,0,0];write(outputs[name]/f'frame_{fi:02}_marked.ply',xyz,marked)
        m=valid;bm=m&e
        row={'method':name,'frame':int(frames[fi]['frame']),'target_count':int(target.sum()),'moved_count':int(changed.sum()),'target_fraction':float(target.mean()),'moved_fraction':float(changed.mean()),'mae_all_m':float(np.abs(out[m]-gt[m]).mean()),'mae_boundary_m':float(np.abs(out[bm]-gt[bm]).mean()),'mae_outside_boundary_m':float(np.abs(out[m&~e]-gt[m&~e]).mean())}
        rows.append(row);methods[name]=row
      # shared-target color view for all methods
      panels=[rgb[fi]]
      for name in outputs:
        panel=rgb[fi].copy();panel[target]=[255,220,0]
        row=next(q for q in rows if q['method']==name and q['frame']==int(frames[fi]['frame']))
        # Recompute changed mask for overlay
        if name=='B002-frozen-target':changed=target
        elif name=='B003-rgb-assignment':changed=target
        else:
          choose=np.abs(near-gt)<=np.abs(far-gt);best=np.where(choose,near,far);changed=target&(np.abs(best-gt)<np.abs(depth[fi]-gt))
        panel[changed]=[255,0,0];panels.append(panel)
      canvas=Image.new('RGB',(W*4,H+24),'white');draw=ImageDraw.Draw(canvas);titles=['RGB','B002 depth split','B003 RGB choice','B004 GT oracle']
      for j,(im,title) in enumerate(zip(panels,titles)):canvas.paste(Image.fromarray(im),(j*W,24));draw.text((j*W+4,4),title,fill='black')
      canvas.save(outputs['B002-frozen-target']/f'frame_{fi:02}_shared_comparison.jpg',quality=94)
    with (outputs['B002-frozen-target'].parent/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name,d in outputs.items():
      subset=[r for r in rows if r['method']==name and r['frame']!=0]
      summary={k:float(np.mean([r[k] for r in subset])) for k in ('target_fraction','moved_fraction','mae_all_m','mae_boundary_m','mae_outside_boundary_m')}
      (d.parent/'summary.json').write_text(json.dumps({'equal_frame_mean_frames_10_20_30':summary},indent=2)+'\n')
      manifest['methods'][name]={'path':str(d.relative_to(ROOT)),'summary':summary}
    (outputs['B002-frozen-target'].parent/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
