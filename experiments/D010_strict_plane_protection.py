"""Compare stricter plane protection with frozen D008 proposals and D009 edits."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from C001_confidence_error import sha, write_csv
from D006_joint_view_comparison import unproject, write_cloud
from D007_kitti_linear_transfer import path_solver
from D008_planar_gate_grid import ROOT, load_hypersim, load_kitti, local_range, reprojection

D008 = ROOT / "results/D008-planar-gate-grid-001"
D009 = ROOT / "results/D009-multiview-yellow-002"
STRICT = {
    "all8_tol050": (0.005, None),
    "all8_tol025": (0.0025, None),
    "all8_tol025_verify5": (0.0025, 0.005),
}


def residuals(z, protected):
    """Fit every 3x3 noncenter sample and check the same plane at a second scale."""
    h, w = z.shape
    p = protected.copy()
    p[[0, -1], :] = False
    p[:, [0, -1]] = False
    y, x = np.nonzero(p)
    near = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    design = np.column_stack((near[:, 1], near[:, 0], np.ones(len(near))))
    values = z[y[:, None] + near[:, 0], x[:, None] + near[:, 1]].astype(np.float64)
    coefficients = (1 / values) @ np.linalg.pinv(design).T
    r3, r5 = np.full(z.shape, np.inf), np.full(z.shape, np.inf)

    def fit_error(offsets, subset):
        xy = np.column_stack((offsets[:, 1], offsets[:, 0], np.ones(len(offsets))))
        depths = z[y[subset, None] + offsets[:, 0], x[subset, None] + offsets[:, 1]]
        predicted = coefficients[subset] @ xy.T
        ratio = np.divide(1., predicted * depths, out=np.full_like(predicted, np.inf), where=predicted > 0)
        return np.abs(1. - ratio).max(axis=1)

    all_3x3 = np.vstack((near, [0, 0]))
    r3[y, x] = fit_error(all_3x3, np.ones(len(y), bool))
    common = (y >= 2) & (y < h - 2) & (x >= 2) & (x < w - 2)
    outer = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
                      if max(abs(dy), abs(dx)) == 2])
    r5[y[common], x[common]] = fit_error(outer, common)
    return r3, r5


def lidar_edge_proxy(gt, valid):
    """Relatively large jump between valid sparse LiDAR samples on a row or column."""
    edge = np.zeros(gt.shape, bool)
    for step in (1, 2, 3):
        for a, b in ((np.s_[:, :, :-step], np.s_[:, :, step:]),
                     (np.s_[:, :-step, :], np.s_[:, step:, :])):
            qa, qb = gt[a], gt[b]
            jump = valid[a] & valid[b] & (np.abs(qb - qa) > .10 * np.minimum(qa, qb))
            edge[a] |= jump
            edge[b] |= jump
    return edge


def write_outputs(folder, data, modes, old_blue, masks, selected):
    images = data["rgb"]
    h, w = images.shape[1:3]
    frame = 3 if data["name"] == "kitti" else 1
    cols = {"old_blue": old_blue, **masks}
    canvas = Image.new("RGB", (w * len(cols), h + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, blue) in enumerate(cols.items()):
        rgb = images[frame].copy()
        rgb[old_blue[frame] & ~blue[frame]] = (255, 155, 0)
        rgb[blue[frame]] = (0, 195, 255)
        canvas.paste(Image.fromarray(rgb), (i*w, 24))
        draw.text((i*w+5, 5), f"{label} | blue: protected, orange: released", fill="black")
    canvas.save(folder/"plane_protection.png")
    raw = data["raw"]
    colors = images.reshape(-1, 3)
    for name, depth in modes.items():
        if name == "raw":
            continue
        xyz = np.concatenate([unproject(z, k, p) for z,k,p in zip(depth,data["k"],data["pose"])])
        write_cloud(folder/f"{name}.ply",xyz,colors)
        marked = images.copy()
        marked[selected] = (255, 220, 0)
        marked[masks.get(name, old_blue)] = (0, 195, 255)
        moved = (np.abs(depth-raw)*data["scale"]) >= .001
        marked[moved] = (255, 0, 0)
        write_cloud(folder/f"{name}_marked.ply",xyz,marked.reshape(-1,3))


def inspect_domain(data, destination):
    label = "selected" if data["name"]=="hypersim" else "hypersim_transfer"
    reference = D008/data["name"]/"depths.npz"
    prior = D009/data["name"]/"depths.npz"
    with np.load(reference) as d, np.load(prior) as p:
        raw, blue, planar = (d[k] for k in ("raw",label+"_protect","plane_eval_mask"))
        baseline = p["two_views"]
        assert np.array_equal(raw, data["raw"])
        assert np.array_equal(baseline[blue],raw[blue])
        prior_before_votes = p["d008"]
    selected = np.stack([local_range(z)>.03 for z in raw])
    cutoff = np.quantile(data["confidence"], .10, axis=(1,2))[:, None, None]
    unguarded = data["baseline"] + .50*np.where(data["confidence"] <= cutoff,
                                               data["goal"]-data["baseline"], 0)
    assert np.array_equal(np.where(blue,raw,unguarded),prior_before_votes)
    residual = [residuals(z,b) for z,b in zip(raw,blue)]
    r3,r5 = (np.stack([item[i] for item in residual]) for i in (0,1))
    masks = {}
    modes = dict(raw=raw,d009=baseline)
    for name,(tol3,tol5) in STRICT.items():
        keep = blue & (r3 <= tol3)
        if tol5 is not None:
            keep &= r5 <= tol5
        masks[name] = keep
        released = blue & ~keep
        modes[name] = np.where(released,unguarded,baseline)
        assert np.array_equal(modes[name][~released],baseline[~released])
    edges = data["target"] if data["name"]=="hypersim" else lidar_edge_proxy(data["gt"],data["valid"])
    reproj = reprojection(data,modes,selected)
    rows = []
    for name,z in modes.items():
        pair = [r for r in reproj if r["method"]==name]
        keep = masks.get(name,blue if name=="d009" else np.zeros_like(blue))
        released = blue & ~keep if name!="raw" else np.zeros_like(blue)
        error = np.abs(z*data["scale"]-data["gt"])*100
        masks_eval = dict(all_gt=data["valid"], edge=edges, planar=planar)
        row = dict(method=name, protected=int(keep[1:].sum()), released=int(released[1:].sum()),
                   released_moved=int((released[1:] & (np.abs(z-baseline)[1:]*data["scale"]>=.001)).sum()),
                   protected_edge=int((edges[1:]&keep[1:]).sum()),
                   protected_planar=int((planar[1:]&keep[1:]).sum()),
                   reproj_mae_cm=sum(r["error_sum_cm"] for r in pair)/sum(r["points"] for r in pair))
        for label, mask in masks_eval.items():
            err = error[1:][mask[1:]]
            row[label+"_mae_cm"] = float(err.mean()) if err.size else None
            row[label+"_pixels"] = int(err.size)
        rows.append(row)
    destination.mkdir()
    write_csv(destination/"metrics.csv",rows)
    write_csv(destination/"reprojection_pairs.csv",reproj)
    np.savez_compressed(destination/"depths.npz",**modes, old_protect=blue,
                        gt_edge_evaluation_mask=edges, planar_evaluation_mask=planar,
                        **{name+"_protect":mask for name,mask in masks.items()})
    write_outputs(destination,data,modes,blue,masks,selected)
    return dict(frames=list(data["frames"]), results=rows, d008_sha256=sha(reference),d009_sha256=sha(prior))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=ROOT/"results/D010-strict-plane-protection-001")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    results = {}
    for data in (load_hypersim(), load_kitti(path_solver(args.solver))):
        name = data["name"]
        results[name] = inspect_domain(data,args.out/name)
        print(name,json.dumps(results[name]["results"],indent=2),flush=True)
    (args.out/"manifest.json").write_text(json.dumps(dict(
        code="D010", status="completed", strict_conditions=STRICT,
        rule="least squares inverse Z from 8 neighbors; check all 8 and center; optional outer 5x5 ring on same plane",
        baseline="D009 two views; release old protected points and use the original D008 proposals only on newly released points",
        kitti_edge_proxy="same-axis valid LiDAR samples no more than 3 pixels apart with relative Z jump >10%; not a dense edge truth",
        script_sha256=sha(Path(__file__)), results=results),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
