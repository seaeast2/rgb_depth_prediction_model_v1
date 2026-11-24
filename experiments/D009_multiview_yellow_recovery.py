"""Decide remaining yellow pixels by multi-view support and diagnose KITTI red points."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from C001_confidence_error import sha, write_csv
from C002d_fixed_rgb_anchor import find_anchors
from D006_joint_view_comparison import project, render, unproject, write_cloud
from D007_kitti_linear_transfer import candidates, path_solver
from D008_planar_gate_grid import D007, ROOT, load_hypersim, local_range, reprojection

D008 = ROOT / "results/D008-planar-gate-grid-001"
MOVE_M = 0.001
DEPTH_MATCH = 0.02
MARGIN = 0.005
OCCLUSION = 0.05
CYCLE_PX = 1.5
MOVE_FRACTION = 0.50


def kitti_input():
    path = D007 / "depths.npz"
    with np.load(path) as z:
        data = {key: z[key] for key in ("raw", "rgb", "confidence", "intrinsics", "world_to_camera",
                                       "gt_z_m", "lidar_valid", "frames", "scale")}
        data["baseline"] = z["c002d"]
    valid = data["lidar_valid"]
    return dict(name="kitti", raw=data["raw"], rgb=data["rgb"], confidence=data["confidence"],
                k=data["intrinsics"], pose=data["world_to_camera"], gt=data["gt_z_m"], valid=valid,
                frames=data["frames"].tolist(), scale=float(data["scale"]), baseline=data["baseline"],
                target=valid,
                hashes={"d007_cache_sha256": sha(path)})


def camera_world(rays, z, pose):
    return (rays * z[:, None] - pose[:, 3]) @ np.linalg.inv(pose[:, :3]).T


def hypothesis_evidence(pixels, options, available, source, data):
    """Compare keep/near/far on the same unoccluded views."""
    raw, k, poses = data["raw"], data["k"], data["pose"]
    h, w = raw.shape[-2:]
    y, x = np.divmod(pixels, w)
    bearings = np.stack((x,y,np.ones_like(x)), axis=-1) @ np.linalg.inv(k[source]).T
    worlds = [camera_world(bearings, np.where(available[:,j], options[:,j], options[:,0]), poses[source])
              for j in range(3)]
    y_grid, x_grid = np.indices((h,w))
    common_count = np.zeros(len(pixels), np.int16)
    votes = np.zeros((len(pixels), 2), np.int16)
    any_overlap = np.zeros(len(pixels), bool)
    for view in range(len(raw)):
        if view == source:
            continue
        target_rays = np.stack((x_grid,y_grid,np.ones_like(x_grid)), -1) @ np.linalg.inv(k[view]).T
        errors = []
        visible = []
        cycles = []
        for j, points in enumerate(worlds):
            z, projected, inside = project(points, k[view], poses[view], (h,w))
            ref = raw[view].ravel()[projected]
            rel = (z-ref)/ref
            # Points behind a foreground sample beyond this tolerance are not comparable.
            visible.append(inside & (rel <= OCCLUSION) & available[:,j])
            errors.append(np.abs(rel))
            if j:
                sampled_world = camera_world(target_rays.reshape(-1,3)[projected], ref, poses[view])
                camera = sampled_world @ poses[source][:,:3].T + poses[source][:,3]
                uvh = camera @ k[source].T
                positive = camera[:,2] > 0
                uv = uvh[:,:2] / np.where(positive, uvh[:,2], 1.)[:,None]
                cycles.append(positive & (np.hypot(uv[:,0]-x, uv[:,1]-y) <= CYCLE_PX))
        common = visible[0] & visible[1] & visible[2]
        any_overlap |= visible[0] & (visible[1] | visible[2])
        common_count += common
        for side in (0,1):
            own, other = errors[side+1], errors[2-side]
            winner = (common & cycles[side] & (own <= DEPTH_MATCH) &
                      (own+MARGIN <= errors[0]) & (own+MARGIN <= other))
            votes[:,side] += winner
    return votes, common_count, any_overlap


def old_red_audit(data, original, current, protected, all_selected, image_path):
    """Inspect D008's actual red pixels using original anchors and LiDAR."""
    audits = []
    scale = data["scale"]
    h, w = original.shape[1:]
    canvas = Image.new("RGB", (3 * w, 2 * (h + 24)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(data["frames"]):
        z, base, out = original[i], data["baseline"][i], current[i]
        gt, valid = data["gt"][i], data["valid"][i]
        target, anchors, _ = find_anchors(data["rgb"][i], all_selected[i])
        available = anchors >= 0
        ap = target[available]
        direct = np.zeros(z.size, bool)
        direct[ap] = True
        direct = direct.reshape(z.shape)
        targets = np.full_like(z, np.nan)
        targets.ravel()[ap] = z.ravel()[anchors[available]]
        # D008 grid07 applies exactly 50% of the Linear route on remaining points.
        targets[~direct] = base[~direct]+2*(out[~direct]-base[~direct])
        red = np.abs(out-z)*scale >= MOVE_M
        wrong_side = ((out-z)*(gt-z*scale) < 0)
        rgb = data["rgb"][i].copy()
        rgb[red & direct] = (55, 176, 255)
        rgb[red & ~direct] = (220, 56, 203)
        rgb[red & valid & wrong_side] = (255, 70, 0)
        x, y = i % 3 * w, i // 3 * (h + 24)
        canvas.paste(Image.fromarray(rgb), (x, y + 24))
        draw.text((x+5, y+4), f"{frame} | blue: anchor, magenta: Linear, orange: wrong LiDAR direction",
                  fill="black")
        for stage, mask in (("anchor", red & direct), ("linear", red & ~direct)):
            assert not (mask & protected[i]).any()
            gt_mask = mask & valid
            old_err = np.abs(z[gt_mask]*scale-gt[gt_mask])
            new_err = np.abs(out[gt_mask]*scale-gt[gt_mask])
            current_goal_gap = (np.abs(out[mask]-targets[mask])*scale)
            neighbor_count = new_target_jumps = 0
            for a,b in ((np.s_[:, :-1],np.s_[:,1:]), (np.s_[:-1,:],np.s_[1:,:])):
                # Count newly introduced differences only among relatively smooth raw pairs in this stage.
                comparable = mask[a]&mask[b] & (np.abs(z[a]-z[b]) <= .03*np.minimum(z[a],z[b]))
                separated = np.abs(targets[a]-targets[b]) > .05*np.minimum(targets[a],targets[b])
                neighbor_count += int(comparable.sum())
                new_target_jumps += int((comparable & separated).sum())
            audits.append(dict(frame=int(frame), calibration=(i==0), stage=stage, red_points=int(mask.sum()),
                               pulled=int((mask & (out<z)).sum()), pushed=int((mask & (out>z)).sum()),
                               median_gap_to_goal_m=float(np.median(current_goal_gap)) if mask.any() else None,
                               lidar=int(gt_mask.sum()), wrong_direction=int((gt_mask & wrong_side).sum()),
                               worsened=int((new_err>old_err+1e-6).sum()),
                               raw_abs_error_m_sum=float(old_err.sum()),
                               corrected_abs_error_m_sum=float(new_err.sum()),
                               adjacent_smooth_pairs=neighbor_count, goal_jump_pairs=new_target_jumps))
    canvas.save(image_path)
    return audits


def export(folder, data, maps, selected, protected, yellow, baseline_key="d008"):
    raw, rgb, k, poses = (data[key] for key in ("raw","rgb","k","pose"))
    h,w = raw.shape[-2:]
    canvas = Image.new("RGB",(w*len(maps), 2*(h+24)), "white")
    draw = ImageDraw.Draw(canvas)
    colors = rgb.reshape(-1,3)
    view = poses[0].copy()
    view[:,3] += np.array([-0.10,0,0.01], np.float32)
    for j,(name,z) in enumerate(maps.items()):
        world = np.concatenate([unproject(dep, km, pm) for dep,km,pm in zip(z,k,poses)])
        write_cloud(folder/f"{name}_merged.ply",world,colors)
        marks = rgb.copy()
        marks[selected]=(255,220,0)
        marks[protected]=(0,195,255)
        marks[np.abs(z-raw)*data["scale"]>=MOVE_M]=(255,0,0)
        write_cloud(folder/f"{name}_merged_marked.ply",world,marks.reshape(-1,3))
        for i,p in enumerate((poses[0],view)):
            x,y=j*w,i*(h+24)
            canvas.paste(Image.fromarray(render(world,colors,k[0],p,(h,w))),(x,y+24))
            draw.text((x+5,y+4),f"{name} | {'offset view' if i else 'reference view'}",fill="black")
    canvas.save(folder/"merged_preview.png")
    main = "one_view"
    views = len(poses)
    canvas = Image.new("RGB", (w*3, (h+24)*((views+2)//3)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, f in enumerate(data["frames"]):
        pic = rgb[i].copy()
        pic[yellow[i]] = (255,220,0)
        pic[np.abs(maps[main][i]-maps[baseline_key][i])*data["scale"]>=MOVE_M] = (255,0,0)
        x,y=i%3*w,i//3*(h+24)
        canvas.paste(Image.fromarray(pic),(x,y+24))
        draw.text((x+5,y+4),f"Frame {f} | red: new moved, yellow: eligible search",fill="black")
    canvas.save(folder/"new_movements.png")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--solver", type=Path, required=True)
    args.add_argument("--out", type=Path, default=ROOT/"results/D009-multiview-yellow-001")
    opt = args.parse_args()
    solve = path_solver(opt.solver)
    opt.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for data in (load_hypersim(),kitti_input()):
        domain = data["name"]
        folder = opt.out/domain
        folder.mkdir()
        ref = D008/domain/"depths.npz"
        label = "selected" if domain=="hypersim" else "hypersim_transfer"
        with np.load(ref) as z:
            assert np.array_equal(z["raw"],data["raw"])
            current,protected = z[label],z[label+"_protect"]
            data["planar"] = z["plane_eval_mask"]
        z0 = data["raw"]
        selected = np.stack([local_range(z)>.03 for z in z0])
        yellow = selected & ~protected & (np.abs(current-z0)*data["scale"]<MOVE_M)
        if domain=="hypersim":
            yellow[0]=False  # Keep Hypersim's calibration frame as an unchanged donor.
        maps = dict(d008=current, one_view=current.copy(), two_views=current.copy())
        counts = []
        for i,frame in enumerate(data["frames"]):
            if not yellow[i].any():
                continue
            target, anchors, _ = find_anchors(data["rgb"][i], selected[i])
            # A yellow pixel with a nominal direct anchor can still be reconsidered.
            anchors = np.where(yellow[i].ravel()[target], -1, anchors)
            cand,_ = candidates(data["rgb"][i], z0[i], selected[i], target,anchors,yellow[i],solve)
            p = cand["target_flat"]
            assert np.array_equal(p,np.flatnonzero(yellow[i]))
            options,available = cand["candidate_depth_m"].copy(),cand["available"]
            options[:,0] = current[i].ravel()[p]
            votes, common, overlap = hypothesis_evidence(p,options,available,i,data)
            winner = votes.argmax(axis=1)
            arange = np.arange(len(p))
            record = dict(frame=int(frame), yellow=len(p), both_candidates=int(available[:,1:].all(1).sum()),
                          comparable=int((common>0).sum()), any_either_overlap=int(overlap.sum()),
                          conflicting=int((votes.min(1)>0).sum()))
            for limit,name in ((1,"one_view"),(2,"two_views")):
                accepted = (votes[arange,winner]>=limit) & (votes.min(1)==0)
                q = p[accepted]
                chosen = options[arange,winner+1]
                maps[name][i].ravel()[q] = options[accepted,0]+MOVE_FRACTION*(chosen[accepted]-options[accepted,0])
                new = maps[name][i].ravel()[p]
                record[name+"_accepted"] = int(accepted.sum())
                record[name+"_moved"] = int((np.abs(new-options[:,0])*data["scale"]>=MOVE_M).sum())
            counts.append(record)
            np.savez_compressed(folder/f"frame_{frame:02d}_support.npz",target_flat=p,
                                options=options,votes=votes,comparisons=common,available=available,
                                anchors=cand["anchor_flat"],path_cost=cand["path_cost"])
            print(domain,record,flush=True)
        for depth in maps.values():
            assert np.array_equal(depth[~yellow],current[~yellow])
        all_maps = dict(raw=z0, **maps)
        agreements = reprojection(data,all_maps,selected)
        metric_rows = []
        for name,depth in all_maps.items():
            err = np.abs(depth*data["scale"]-data["gt"])*100
            pool = [x for x in agreements if x["method"]==name]
            row = dict(method=name, reproj_mae_cm=sum(x["error_sum_cm"] for x in pool)/sum(x["points"] for x in pool),
                       reproj_samples=sum(x["points"] for x in pool))
            for key,mask in (("primary",data["target"]),("yellow",yellow&data["valid"]),("plane",data["planar"])):
                selected_err = err[1:][mask[1:]]
                row[key+"_pixels"] = int(selected_err.size)
                row[key+"_mae_cm"] = float(selected_err.mean()) if selected_err.size else None
            metric_rows.append(row)
        write_csv(folder/"support_counts.csv",counts)
        write_csv(folder/"metrics.csv",metric_rows)
        write_csv(folder/"reprojection_pairs.csv",agreements)
        if domain=="kitti":
            audit = old_red_audit(data,z0,current,protected,selected,folder/"old_red_audit.png")
            write_csv(folder/"old_red_audit.csv",audit)
        np.savez_compressed(folder/"depths.npz",**all_maps,yellow=yellow,protected=protected)
        export(folder,data,maps,selected,protected,yellow)
        summary[domain]=dict(ref_sha256=sha(ref), inputs=data["hashes"], counts=counts, metrics=metric_rows)
    (opt.out/"manifest.json").write_text(json.dumps(dict(
        code="D009", status="completed", thresholds=dict(depth_agreement=DEPTH_MATCH,
          difference_margin=MARGIN,occlusion=OCCLUSION,round_trip_px=CYCLE_PX,move_fraction=MOVE_FRACTION),
        candidates="D001-style nearest anchor on each side, existing D008 yellow only",
        votes="same view must compare all three; raw reference depth; no conflicting votes; 1 or 2 supporting views",
        script_sha256=sha(Path(__file__)), results=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
