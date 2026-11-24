"""B003 RGB surface choice and B004 GT oracle diagnostic on ai_001_001 only."""
import csv,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]; INPUT=ROOT/'results/B001-inputs-001'; H,W=384,512
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])

def write_ply(path,xyz,rgb):
    pts=np.empty(H*W,DT)
    for j,c in enumerate('xyz'):pts[c]=xyz[...,j].ravel()
    for j,c in enumerate(('red','green','blue')):pts[c]=rgb[...,j].ravel()
    header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    with path.open('wb') as f:f.write(header);pts.tofile(f)

def gt_edges(gt,valid):
    edge=np.zeros_like(valid)
    q=valid[:,:-1]&valid[:,1:]&(np.maximum(gt[:,:-1],gt[:,1:])>1.05*np.minimum(gt[:,:-1],gt[:,1:]));edge[:,:-1]|=q;edge[:,1:]|=q
    q=valid[:-1,:]&valid[1:,:]&(np.maximum(gt[:-1,:],gt[1:,:])>1.05*np.minimum(gt[:-1,:],gt[1:,:]));edge[:-1,:]|=q;edge[1:,:]|=q
    return cv2.dilate(edge.astype('uint8'),np.ones((3,3),np.uint8))>0

def candidates(depth,k):
    pad=k//2;p=np.pad(depth,pad,mode='edge'); arrays=[]; offsets=[]
    for dy in range(k):
        for dx in range(k):
            if dy==pad and dx==pad:continue
            arrays.append(p[dy:dy+H,dx:dx+W]);offsets.append((dy-pad,dx-pad))
    vals=np.stack(arrays,-1); order=np.argsort(vals,axis=-1); s=np.take_along_axis(vals,order,-1); gaps=np.diff(s,axis=-1);cut=gaps.argmax(-1);gap=gaps.max(-1);n=s.shape[-1]
    lc=cut+1;rc=n-lc;lo=s[...,0];hi=s[...,-1]
    near=np.nanmedian(np.where(np.arange(n)<lc[...,None],s,np.nan),axis=-1);far=np.nanmedian(np.where(np.arange(n)>=lc[...,None],s,np.nan),axis=-1)
    lo_max=np.take_along_axis(s,cut[...,None],-1)[...,0];hi_min=np.take_along_axis(s,(cut+1)[...,None],-1)[...,0]
    ok=(lc>=2)&(rc>=2)&(gap>=lo_max-lo)&(gap>=hi-hi_min)
    # 3x3 depth range threshold, shared with B002.
    jump=(vals.max(-1)-vals.min(-1))/np.maximum(np.abs(depth),1e-6)
    t=(depth-near)/np.maximum(far-near,1e-6);target=(jump>.03)&ok&(t>.1)&(t<.9)
    labels=order>cut[...,None]
    return near,far,target,vals,offsets,labels

def main():
    outputs={name:ROOT/f'results/{name}-001/ai_001_001' for name in ('B003-rgb-assignment','B004-gt-oracle')}
    for o in outputs.values():o.mkdir(parents=True,exist_ok=True)
    src=INPUT/'ai_001_001'
    with np.load(src/'predictions.npz') as d: rgbs=d['rgb'];raw=d['depth'].astype(np.float32);Ks=d['intrinsics'];exts=d['extrinsics']
    frames=json.loads((src/'manifest.json').read_text())['frames'];gts=[]
    for fr in frames:
        with np.load(INPUT/'data'/fr['depth']['path']) as d:z=np.squeeze(d['data']).astype(np.float32)
        gts.append(cv2.resize(z,(W,H),interpolation=cv2.INTER_NEAREST))
    gts=np.stack(gts);valids=np.isfinite(gts)&(gts>=.1)&(gts<=80)&np.isfinite(raw)&(raw>0)
    e0=gt_edges(gts[0],valids[0]);scale=float(np.median(gts[0][valids[0]&~e0]/raw[0][valids[0]&~e0]));depth=raw*scale
    metric=[]; manifest={'scene':'ai_001_001','frames':[f['frame'] for f in frames],'scale':scale,'threshold':.03,'split_fraction':.7,'colors':{'selected':'yellow','moved':'red'},'methods':{}}
    for method in ('B003-rgb-assignment','B004-gt-oracle'):
      outdir=outputs[method]; method_data=[]
      for fi in range(4):
        gt=gts[fi];valid=valids[fi];edge=gt_edges(gt,valid); rgb=rgbs[fi]
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
        new=depth[fi].copy();selected_all=np.zeros((H,W),bool);moved_all=np.zeros((H,W),bool)
        y,x=np.indices((H,W)); ray=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(Ks[fi]).T
        k=5; near,far,target,vals,offsets,labels=candidates(depth[fi],k)
        # Build median Lab color of each depth cluster from its neighbor pixels.
        color_samples=[]
        for dy,dx in offsets:
            shifted=np.roll(np.roll(lab,dy,axis=0),dx,axis=1);color_samples.append(shifted)
        color_samples=np.stack(color_samples,-2)
        labels=vals>((near+far)[...,None]*.5)
        med_near=np.nanmedian(np.where((~labels)[...,None],color_samples,np.nan),axis=-2)
        med_far=np.nanmedian(np.where(labels[...,None],color_samples,np.nan),axis=-2)
        dnear=np.linalg.norm(lab-med_near,axis=-1);dfar=np.linalg.norm(lab-med_far,axis=-1)
        selected_all=target.copy()
        if method=='B003-rgb-assignment': choose_near=dnear<=dfar
        else:
            errnear=np.abs(near-gt);errfar=np.abs(far-gt);errraw=np.abs(depth[fi]-gt)
            choose_near=errnear<=errfar
            # Oracle declines a move if neither candidate improves on the original prediction.
            target &= np.minimum(errnear,errfar)<errraw
        cut=near+.7*(far-near);assigned=np.where(choose_near,near,far);new[target]=assigned[target]
        changed=target&(np.abs(new-depth[fi])>1e-7);moved_all|=changed
        xyz=(ray*new[...,None]-exts[fi,:,3])@np.linalg.inv(exts[fi,:,:3]).T
        write_ply(outdir/f'frame_{fi:02}_depth.ply',xyz,rgb)
        marked=rgb.copy();marked[selected_all]=[255,220,0];marked[moved_all]=[255,0,0]
        write_ply(outdir/f'frame_{fi:02}_marked.ply',xyz,marked)
        mask=valid;bm=mask&edge;row={'method':method,'frame':int(frames[fi]['frame']),'scale':scale,'selected_count':int(selected_all.sum()),'moved_count':int(moved_all.sum()),'selected_fraction':float(selected_all.mean()),'moved_fraction':float(moved_all.mean()),'mae_all_m':float(np.abs(new[mask]-gt[mask]).mean()),'mae_boundary_m':float(np.abs(new[bm]-gt[bm]).mean()) if bm.any() else None,'mae_outside_boundary_m':float(np.abs(new[mask&~edge]-gt[mask&~edge]).mean())}
        metric.append(row);method_data.append(row)
        # RGB, GT depth, raw depth, selected/moved mask panels.
        depth_rgb=cv2.applyColorMap((np.clip(np.nan_to_num(depth[fi]),0,30)/30*255).astype('uint8'),cv2.COLORMAP_TURBO)
        gt_rgb=cv2.applyColorMap((np.clip(np.nan_to_num(gt),0,30)/30*255).astype('uint8'),cv2.COLORMAP_TURBO)
        panels=[rgb,gt_rgb,depth_rgb,marked];titles=['RGB','GT depth','input depth','selected yellow, moved red']
        canvas=Image.new('RGB',(W*4,H+24),'white');draw=ImageDraw.Draw(canvas)
        for j,(im,title) in enumerate(zip(panels,titles)):canvas.paste(Image.fromarray(im),(j*W,24));draw.text((j*W+4,4),title,fill='black')
        canvas.save(outdir/f'frame_{fi:02}_comparison.jpg',quality=94)
      manifest['methods'][method]={'output':str(outdir.relative_to(ROOT)),'frames':method_data}
    with (ROOT/'results/B003-rgb-assignment-001/metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(metric[0]));w.writeheader();w.writerows(metric)
    for method,name in (('B003-rgb-assignment','B003-rgb-assignment'),('B004-gt-oracle','B004-gt-oracle')):
      subset=[r for r in metric if r['method']==name and r['frame']!=0]
      summary={m:float(np.mean([r[m] for r in subset if r[m] is not None])) for m in ('selected_fraction','moved_fraction','mae_all_m','mae_boundary_m','mae_outside_boundary_m')}
      (ROOT/f'results/{name}-001/summary.json').write_text(json.dumps({'evaluated_frames':len(subset),'mean':summary},indent=2)+'\n')
    (ROOT/'results/B003-rgb-assignment-001/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({m:json.load(open(ROOT/f'results/{m}-001/summary.json'))['mean'] for m in ('B003-rgb-assignment','B004-gt-oracle')},indent=2))
if __name__=='__main__':main()
