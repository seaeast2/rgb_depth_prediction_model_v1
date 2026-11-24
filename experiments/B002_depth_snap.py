"""B002 snap intermediate boundary depths to local near/far depth surfaces."""
import csv,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]; INPUT=ROOT/'results/B001-inputs-001'; OUT=ROOT/'results/B002-depth-snap-001'
H,W=384,512
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])

def ply(path,xyz,rgb,keep):
    pts=np.empty(int(keep.sum()),DT)
    for j,c in enumerate('xyz'): pts[c]=xyz[...,j][keep]
    for j,c in enumerate(('red','green','blue')): pts[c]=rgb[...,j][keep]
    header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    with path.open('wb') as f: f.write(header);pts.tofile(f)

def candidates(depth,kernel,threshold):
    pad=kernel//2; padded=np.pad(depth,pad,mode='edge'); vals=[]
    for dy in range(kernel):
        for dx in range(kernel):
            if dy==pad and dx==pad: continue
            vals.append(padded[dy:dy+H,dx:dx+W])
    v=np.stack(vals,-1); s=np.sort(v,axis=-1); gaps=np.diff(s,axis=-1)
    cut=np.argmax(gaps,axis=-1); gap=np.max(gaps,axis=-1)
    count=s.shape[-1]; idx=np.arange(count-1)
    lo=s[np.arange(H)[:,None],np.arange(W)[None,:],cut]
    hi=s[np.arange(H)[:,None],np.arange(W)[None,:],cut+1]
    # Require at least two neighbors on either surface and a gap larger than each group's spread.
    left_count=cut+1; right_count=count-left_count
    lo_min=s[...,0]; lo_max=lo; hi_min=hi; hi_max=s[...,-1]
    valid=(left_count>=2)&(right_count>=2)&(gap>=(lo_max-lo_min))&(gap>=(hi_max-hi_min))
    localrange=s[...,-1]-s[...,0]
    center=depth
    isedge=(localrange/np.maximum(np.abs(center),1e-6)>threshold)
    near=np.nanmedian(np.where(np.arange(count)<left_count[...,None],s,np.nan),axis=-1)
    far=np.nanmedian(np.where(np.arange(count)>=left_count[...,None],s,np.nan),axis=-1)
    t=(center-near)/np.maximum(far-near,1e-6)
    move=isedge&valid&(t>.1)&(t<.9)
    return near,far,move

def main():
    OUT.mkdir(parents=True,exist_ok=True); rows=[]; manifest={'code':'B002','action':'snap intermediate center depth to local near/far neighbor median along original pixel ray','candidate_rule':'largest sorted gap among 3x3 or 5x5 neighbors excluding center; at least 2 samples per group; gap >= each within-group range','grid':{'kernels':[3,5],'relative_jump_thresholds':[.03,.05],'near_fraction_cutpoints':[.5,.7,.8]},'scenes':{}}
    for scene in sorted(p.name for p in INPUT.iterdir() if p.is_dir() and p.name.startswith('ai_')):
        src=INPUT/scene
        with np.load(src/'predictions.npz') as a: rgb=a['rgb']; raw=a['depth'].astype(np.float32); K=a['intrinsics']; ext=a['extrinsics']
        meta=json.loads((src/'manifest.json').read_text()); frames=meta['frames']; gt=[]
        for r in frames:
            with np.load(INPUT/'data'/r['depth']['path']) as d: z=np.squeeze(d['data']).astype(np.float32)
            gt.append(cv2.resize(z,(W,H),interpolation=cv2.INTER_NEAREST))
        gt=np.stack(gt); valid=np.isfinite(gt)&(gt>=.1)&(gt<=80)&np.isfinite(raw)&(raw>0)
        # Same scale protocol as B001, using first-frame GT away from discontinuities.
        e=np.zeros_like(valid)
        for a,b,va,vb,sa,sb in ((gt[:,:,:-1],gt[:,:,1:],valid[:,:,:-1],valid[:,:,1:],(slice(None),slice(None),slice(None,-1)),(slice(None),slice(None),slice(1,None))), (gt[:,:-1,:],gt[:,1:,:],valid[:,:-1,:],valid[:,1:,:],(slice(None),slice(None,-1),slice(None)),(slice(None),slice(1,None),slice(None)))):
            q=va&vb&(np.maximum(a,b)>1.05*np.minimum(a,b)); e[sa]|=q;e[sb]|=q
        e=np.stack([cv2.dilate(q.astype('uint8'),np.ones((3,3),np.uint8))>0 for q in e]); scale=float(np.median(gt[0][valid[0]&~e[0]]/raw[0] [valid[0]&~e[0]]))
        depth=raw*scale; outscene=OUT/scene;outscene.mkdir(exist_ok=True); sm={'scale':scale,'frames':[]}
        for fi in range(len(gt)):
            y,x=np.indices((H,W)); rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(K[fi]).T
            xyz_cam=rays*depth[fi,...,None]; xyz=(xyz_cam-ext[fi,:,3])@np.linalg.inv(ext[fi,:,:3]).T
            for kernel in (3,5):
              for threshold in (.03,.05):
                near,far,move=candidates(depth[fi],kernel,threshold)
                for frac in (.5,.7,.8):
                    cut=near+frac*(far-near); out=depth[fi].copy(); out[move]=np.where(depth[fi][move]<=cut[move],near[move],far[move])
                    changed=move&(np.abs(out-depth[fi])>1e-7); xyzout=(rays*out[...,None]-ext[fi,:,3])@np.linalg.inv(ext[fi,:,:3]).T
                    tag=f'k{kernel}_j{int(threshold*100):02d}_near{int(frac*100):02d}'
                    if kernel==5 and threshold==.03 and frac==.7:
                        ply(outscene/f'frame_{fi:02}_{tag}.ply',xyzout,rgb[fi],np.ones((H,W),bool))
                    m=valid[fi]; bm=m&e[fi]; row={'scene':scene,'frame':int(frames[fi]['frame']),'kernel':kernel,'jump_threshold':threshold,'near_fraction':frac,'move_fraction':float(changed.mean()),'mae_all_m':float(np.abs(out[m]-gt[fi][m]).mean()),'mae_boundary_m':float(np.abs(out[bm]-gt[fi][bm]).mean()) if bm.any() else None,'mae_outside_boundary_m':float(np.abs(out[m&~e[fi]]-gt[fi][m&~e[fi]]).mean())}
                    rows.append(row)
                    if kernel==5 and threshold==.03 and frac==.7:
                        sm['frames'].append(row)
                        if fi==1:
                            # Main RGB diagnostic for requested default.
                            pass
            # visual comparison for B002 default against raw and B001 3% deletion.
            near,far,move=candidates(depth[fi],5,.03); cut=near+.7*(far-near); out=depth[fi].copy(); out[move]=np.where(depth[fi][move]<=cut[move],near[move],far[move]); changed=move&(out!=depth[fi])
            panels=[rgb[fi],cv2.applyColorMap((np.clip(np.nan_to_num(depth[fi]),0,30)/30*255).astype('uint8'),cv2.COLORMAP_TURBO)]
            for msk,title in ((changed,'B002 moved'),(depth[fi]*0+1>0,'B002 depth')):
                im=rgb[fi].copy(); im[msk]=[255,80,0] if title=='B002 moved' else im[msk];panels.append(im)
            canvas=Image.new('RGB',(W*3,H+24),'white');d=ImageDraw.Draw(canvas)
            for j,(im,title) in enumerate(zip(panels,['RGB','raw depth','moved pixels (orange)'])):canvas.paste(Image.fromarray(im),(j*W,24));d.text((j*W+4,4),title,fill='black')
            canvas.save(outscene/f'frame_{fi:02}_comparison.jpg',quality=92)
        manifest['scenes'][scene]=sm
    with (OUT/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    evalrows=[r for r in rows if r['frame']!=0]; groups={}
    for r in evalrows:
        key=f"k{r['kernel']}_j{int(r['jump_threshold']*100):02d}_near{int(r['near_fraction']*100):02d}";groups.setdefault(key,[]).append(r)
    summary={k:{m:float(np.mean([r[m] for r in v if r[m] is not None])) for m in ('move_fraction','mae_all_m','mae_boundary_m','mae_outside_boundary_m')} for k,v in groups.items()}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'summary.json').write_text(json.dumps({'evaluation_frames_excluding_frame0':len(evalrows),'equal_frame_mean':summary},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
