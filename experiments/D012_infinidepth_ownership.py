"""Compare D011 votes, InfiniDepth surface ownership, and reference ownership."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from C001_confidence_error import sha, write_csv
from D006_joint_view_comparison import project, unproject, write_cloud
from D008_planar_gate_grid import ROOT, load_hypersim, local_range, reprojection
from D009_multiview_yellow_recovery import (
    CYCLE_PX, DEPTH_MATCH, MARGIN, MOVE_M, OCCLUSION, camera_world, kitti_input,
)
from D011_released_edge_pull import D010


D011 = ROOT / "results/D011-released-edge-pull-002"
RADIUS = 24
STEP = np.log1p(0.03)
ORACLE_MARGIN = 0.005
COLORS = {"near": (255,70,35), "far": (30,160,255), "hold": (255,220,0)}


def load_classifier(path):
    method = ctypes.CDLL(str(path.resolve())).classify_surface
    fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    bp = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
    method.argtypes = [fp,ctypes.c_int,ctypes.c_int,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_float,bp]
    method.restype = None
    return method


def classify(reference, pixels, anchors, solver):
    valid = np.isfinite(reference) & (reference > 0)
    logs = np.full(reference.shape, np.nan, dtype=np.float32)
    np.log(reference, out=logs, where=valid)
    result = np.empty(len(pixels), np.int8)
    solver(logs, *logs.shape, np.ascontiguousarray(pixels, dtype=np.int32),
           np.ascontiguousarray(anchors, dtype=np.int32), len(pixels), RADIUS, STEP, result)
    return result


def supports_selected(data, i, pixels, options, label):
    """Use other VGGT-Ω views to check only the selected proposal."""
    raw, k, poses = (data[key] for key in ("raw", "k", "pose"))
    h, w = raw.shape[-2:]
    y, x = np.divmod(pixels, w)
    rays = np.stack((x,y,np.ones_like(x)),axis=-1) @ np.linalg.inv(k[i]).T
    chosen = options[np.arange(len(label)), np.maximum(label,0)+1]
    before = camera_world(rays, options[:,0], poses[i])
    after = camera_world(rays, chosen, poses[i])
    support = np.zeros(len(label), dtype=np.int16)
    for j, truth in enumerate(raw):
        if i == j:
            continue
        z, p, inside = project(after, k[j], poses[j], (h,w))
        old, p_old, old_inside = project(before, k[j], poses[j], (h,w))
        ref = truth.ravel()[p]
        rel = (z-ref)/ref
        old_ref = truth.ravel()[p_old]
        old_rel = (old-old_ref)/old_ref
        old_seen = old_inside & (old_rel <= OCCLUSION)
        yy, xx = np.divmod(p, w)
        other_rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ np.linalg.inv(k[j]).T
        world = camera_world(other_rays, ref, poses[j])
        camera = world @ poses[i][:,:3].T + poses[i][:,3]
        uvh = camera @ k[i].T
        positive = camera[:,2] > 0
        uv = uvh[:,:2] / np.where(positive,uvh[:,2],1.)[:,None]
        cycle = positive & (np.hypot(uv[:,0]-x,uv[:,1]-y) <= CYCLE_PX)
        improvement = ~old_seen | (np.abs(rel)+MARGIN <= np.abs(old_rel))
        support += (label>=0) & inside & (np.abs(rel)<=DEPTH_MATCH) & cycle & improvement
    return support


def endpoint_reference(gt, options, available, scale, valid):
    """Which fixed anchor is closer to reference depth, for sparse LiDAR or diagnosis."""
    endpoint = (options[:,0,None] + 2*(options[:,1:]-options[:,0,None])) * scale
    error = np.abs(endpoint - gt[:,None])
    both = available[:,1:].all(axis=1)
    strong = valid & both & (np.abs(error[:,0]-error[:,1]) > ORACLE_MARGIN * gt)
    label = np.full(len(gt), -1, dtype=np.int8)
    label[strong] = error[strong].argmin(axis=1)
    return label


def export(out, data, maps, labels):
    rgb, k, poses = (data[key] for key in ("rgb","k","pose"))
    n, h, w = rgb.shape[:3]
    for name, depth in maps.items():
        cloud = np.concatenate([unproject(z, camera, pose) for z,camera,pose in zip(depth,k,poses)])
        write_cloud(out/f"{name}_merged.ply",cloud,rgb.reshape(-1,3))
        if name not in labels:
            continue
        colors = rgb.copy()
        surface = labels[name]
        colors[surface == -1] = COLORS["hold"]
        colors[surface == 0] = COLORS["near"]
        colors[surface == 1] = COLORS["far"]
        write_cloud(out/f"{name}_merged_marked.ply",cloud,colors.reshape(-1,3))
    methods = tuple(labels)
    canvas = Image.new("RGB",(w*len(methods), 24+n*(h+22)),"white")
    draw = ImageDraw.Draw(canvas)
    draw.text((7,6),"Surface assignment | red: near | blue: far | yellow: hold | labels at candidate pixels",fill="black")
    for i, frame in enumerate(data["frames"]):
        for j, name in enumerate(methods):
            img = rgb[i].copy()
            surface = labels[name][i]
            img[surface == -1] = COLORS["hold"]
            img[surface == 0] = COLORS["near"]
            img[surface == 1] = COLORS["far"]
            x,y = j*w,24+i*(h+22)
            canvas.paste(Image.fromarray(img),(x,y+22))
            draw.text((x+6,y+4),f"{frame} | {name}",fill="black")
    canvas.save(out/"ownership_comparison.png")


def run_domain(out, data, query_path, solver):
    domain = data["name"]
    folder = D011 / domain
    with np.load(folder/"depths.npz") as d:
        raw, baseline, d011, released, yellow = (d[k] for k in ("raw","d009","two_views","released","yellow"))
    d010 = D010 / domain / "depths.npz"
    with np.load(d010) as d:
        edge, plane = (d[k] for k in ("gt_edge_evaluation_mask","planar_evaluation_mask"))
    with np.load(query_path) as d:
        assert np.array_equal(data["frames"],d["frames"])
        assert hashlib.sha256(data["rgb"].tobytes()).hexdigest() == d["rgb_sha256"].item()
        infini = d["depth"]
    assert infini.shape == baseline.shape and np.array_equal(raw, data["raw"])
    methods = ("d011", "infini", "infini_verified", "reference")
    maps = {"raw": raw, "d009": baseline, **{name: baseline.copy() for name in methods}}
    labels = {name: np.full(raw.shape,-2,dtype=np.int8) for name in methods}
    audit = []
    hashes = {}
    for i, frame in enumerate(data["frames"]):
        if not (released[i] | yellow[i]).any():
            continue
        path = folder / f"frame_{frame:02d}_hypotheses.npz"
        with np.load(path) as d:
            pixels, options, available, anchors, votes = (d[k] for k in
                ("target_flat","proposed_depths","available","anchors","votes"))
        hashes[str(frame)] = sha(path)
        assert np.array_equal(pixels,np.flatnonzero(released[i] | yellow[i]))
        mv = np.where((votes.max(1)>=2)&(votes.min(1)==0),votes.argmax(1),-1)
        pseudo = classify(infini[i],pixels,anchors,solver)
        support = supports_selected(data,i,pixels,options,pseudo)
        verified = np.where(support>=1,pseudo,-1)
        gt = data["gt"][i].ravel()[pixels]
        valid = data["valid"][i].ravel()[pixels]
        endpoint = endpoint_reference(gt, options, available, data["scale"], valid)
        if domain == "hypersim":
            gt_map = np.where(data["valid"][i],data["gt"][i],np.nan)
            reference = classify(gt_map,pixels,anchors,solver)
        else:
            reference = endpoint
        np.savez_compressed(out/f"frame_{frame:02d}_labels.npz", pixels=pixels, d011=mv,
                            infini=pseudo, infini_verified=verified, reference=reference,
                            endpoint_reference=endpoint, chosen_support=support)
        for name, action in zip(methods,(mv,pseudo,verified,reference)):
            labels[name][i].ravel()[pixels] = action
            move = action>=0
            maps[name][i].ravel()[pixels[move]] = options[move,action[move]+1]
            for group, subset in (("released",released[i].ravel()[pixels]),("yellow",yellow[i].ravel()[pixels])):
                comparable = move & subset & (reference>=0)
                endpoint_comparable = move & subset & (endpoint>=0)
                audit.append(dict(frame=int(frame),method=name,group=group,candidates=int(subset.sum()),
                                  near=int((subset & (action==0)).sum()),far=int((subset & (action==1)).sum()),
                                  moved=int((subset & move & (np.abs(maps[name][i].ravel()[pixels]-options[:,0])*data["scale"]>=MOVE_M)).sum()),
                                  reference_labeled=int((subset & (reference>=0)).sum()),
                                  comparable=int(comparable.sum()),agree=int((comparable & (action==reference)).sum()),
                                  endpoint_comparable=int(endpoint_comparable.sum()),
                                  endpoint_agree=int((endpoint_comparable & (action==endpoint)).sum())))
    assert np.array_equal(maps["d011"],d011)
    for name in methods:
        assert np.array_equal(maps[name][~(released|yellow)],baseline[~(released|yellow)])
    # Use the fixed D010 evaluation masks and D011 projection settings.
    pairs = reprojection(data,maps,np.stack([local_range(z)>.03 for z in raw]))
    rows = []
    for name, z in maps.items():
        error = np.abs(z*data["scale"]-data["gt"])*100
        rs = [r for r in pairs if r["method"]==name]
        row = dict(method=name,reproj_n=sum(r["points"] for r in rs),
                   reproj_mae_cm=sum(r["error_sum_cm"] for r in rs)/sum(r["points"] for r in rs))
        masks = dict(primary=data["target"],edge=edge,plane=plane,released=released&data["valid"],
                     yellow=yellow&data["valid"])
        for group, mask in masks.items():
            values = error[1:][mask[1:]]
            row[f"{group}_n"] = len(values)
            row[f"{group}_mae_cm"] = float(values.mean()) if len(values) else None
        rows.append(row)
    write_csv(out/"metrics.csv",rows)
    write_csv(out/"ownership.csv",audit)
    write_csv(out/"reprojection_pairs.csv",pairs)
    np.savez_compressed(out/"depths_and_labels.npz", **maps, infini_depth=infini,
                        **{f"{name}_label": z for name,z in labels.items()})
    export(out,data,maps,labels)
    return dict(query_sha256=sha(query_path),previous_depth_sha256=sha(folder/"depths.npz"),
                geometry_hypotheses=hashes,metrics=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries",type=Path,required=True)
    parser.add_argument("--solver",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    solver = load_classifier(args.solver)
    domains = {}
    for data in (load_hypersim(),kitti_input()):
        name = data["name"]
        (args.out/name).mkdir()
        domains[name] = run_domain(args.out/name,data,args.queries/f"{name}.npz",solver)
        print(name,domains[name]["metrics"],flush=True)
    manifest = dict(code="D012",status="completed",move_fraction=.5,radius_pixels=RADIUS,
                    maximum_neighbour_ratio=1.03,hypersim_reference="GT depth connectivity",
                    kitti_reference="closest fixed VGGT-Ω endpoint at valid sparse LiDAR pixels",
                    inference=json.loads((args.queries/"manifest.json").read_text()),
                    script_sha256=sha(Path(__file__)),
                    classifier_sha256=sha(Path(__file__).with_name("D012_local_surface.cpp")),domains=domains)
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
