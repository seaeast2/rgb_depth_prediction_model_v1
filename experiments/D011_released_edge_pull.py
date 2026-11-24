"""Pull newly unprotected and remaining yellow points toward view-supported edges."""
import argparse
import json
from pathlib import Path

import numpy as np

from C001_confidence_error import sha, write_csv
from C002d_fixed_rgb_anchor import find_anchors
from D007_kitti_linear_transfer import candidates, path_solver
from D008_planar_gate_grid import ROOT, load_hypersim, local_range, reprojection
from D009_multiview_yellow_recovery import (
    CYCLE_PX, DEPTH_MATCH, MARGIN, MOVE_FRACTION, MOVE_M, OCCLUSION,
    export, hypothesis_evidence, kitti_input,
)

D010 = ROOT / "results/D010-strict-plane-protection-001"
STRICT = "all8_tol025_verify5"


def count_group(frame, group, flags, available, common, votes, accepted, changed):
    return dict(frame=int(frame), group=group, candidates=int(flags.sum()),
                both_candidates=int((flags & available[:, 1:].all(axis=1)).sum()),
                comparable=int((flags & (common > 0)).sum()),
                conflicting=int((flags & (votes.min(axis=1) > 0)).sum()),
                one_view_moved=int((flags & accepted["one_view"] & changed["one_view"]).sum()),
                two_views_moved=int((flags & accepted["two_views"] & changed["two_views"]).sum()))


def run_domain(out, data, solver):
    path = D010 / data["name"] / "depths.npz"
    with np.load(path) as d:
        raw, old, old_blue, strict, old_aggressive, edge_eval, plane_eval = (
            d[k] for k in ("raw", "d009", "old_protect", STRICT+"_protect", STRICT,
                          "gt_edge_evaluation_mask", "planar_evaluation_mask")
        )
    assert np.array_equal(raw, data["raw"])
    selected = np.stack([local_range(z) > .03 for z in raw])
    released = old_blue & ~strict
    yellow = selected & ~old_blue & (np.abs(old-raw)*data["scale"] < MOVE_M)
    if data["name"] == "hypersim":
        released[0] = False
        yellow[0] = False
    editable = released | yellow
    assert not (editable & strict).any()
    assert not (editable & (np.abs(old-raw)*data["scale"] >= MOVE_M)).any()
    maps = dict(d009=old, one_view=old.copy(), two_views=old.copy())
    details = []
    for i, frame in enumerate(data["frames"]):
        if not editable[i].any():
            continue
        # Newly strict-blue pixels can act as fixed references. Tested points
        # are excluded from seeding so their edits cannot pull each other.
        targets_for_paths = selected[i] & ~strict[i]
        target, anchors, _ = find_anchors(data["rgb"][i], targets_for_paths)
        retained = ~editable[i].ravel()[target]
        anchors = np.where(retained, anchors, -1)
        cand, _ = candidates(data["rgb"][i],raw[i],targets_for_paths,target,anchors,editable[i],solver)
        pixels = cand["target_flat"]
        assert np.array_equal(pixels, np.flatnonzero(editable[i]))
        available = cand["available"]
        start = old[i].ravel()[pixels]
        anchors_depth = cand["candidate_depth_m"]
        proposals = anchors_depth.copy()
        proposals[:,0] = start
        proposals[:,1:] = start[:,None] + MOVE_FRACTION*(anchors_depth[:,1:]-start[:,None])
        # Score the actual output positions rather than the farther anchor depths.
        votes, common, _ = hypothesis_evidence(pixels,proposals,available,i,data)
        winner = votes.argmax(axis=1)
        arange = np.arange(len(pixels))
        accepted, changed = {}, {}
        for count,label in ((1,"one_view"),(2,"two_views")):
            accepted[label] = (votes[arange,winner]>=count)&(votes.min(axis=1)==0)
            moved = proposals[arange,winner+1]
            subset = accepted[label]
            maps[label][i].ravel()[pixels[subset]] = moved[subset]
            changed[label] = (np.abs(moved-start)*data["scale"]) >= MOVE_M
        kinds = {"released_blue": released[i], "remaining_yellow": yellow[i], "combined": editable[i]}
        for group, group_mask in kinds.items():
            details.append(count_group(frame,group,group_mask.ravel()[pixels],available,common,
                                       votes,accepted,changed))
        np.savez_compressed(out/f"frame_{frame:02d}_hypotheses.npz",target_flat=pixels,
                            released_blue=released[i].ravel()[pixels],anchors=cand["anchor_flat"],
                            proposed_depths=proposals, available=available, votes=votes, common_views=common)
    for z in maps.values():
        assert np.array_equal(z[~editable],old[~editable])
    all_maps = dict(raw=raw,d010_existing_move=old_aggressive,**maps)
    pairs = reprojection(data,all_maps,selected)
    metrics = []
    for label,z in all_maps.items():
        ref = [r for r in pairs if r["method"]==label]
        row = dict(method=label,reproj_mae_cm=sum(r["error_sum_cm"] for r in ref)/sum(r["points"] for r in ref),
                   reproj_samples=sum(r["points"] for r in ref))
        error = np.abs(z*data["scale"]-data["gt"])*100
        for name,mask in (("primary",data["target"]),("edge",edge_eval),("plane",plane_eval),
                          ("released",released&data["valid"]),("yellow",yellow&data["valid"])):
            values = error[1:][mask[1:]]
            row[name+"_points"] = int(values.size)
            row[name+"_mae_cm"] = float(values.mean()) if values.size else None
        metrics.append(row)
    write_csv(out/"support_counts.csv",details)
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"reprojection_pairs.csv",pairs)
    np.savez_compressed(out/"depths.npz",**all_maps,protected=strict,released=released,yellow=yellow)
    export(out,data,maps,selected,strict,editable,baseline_key="d009")
    return dict(source_sha256=sha(path),input_hashes=data["hashes"],metrics=metrics,counts=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=ROOT/"results/D011-released-edge-pull-001")
    args = parser.parse_args()
    solve = path_solver(args.solver)
    args.out.mkdir(parents=True,exist_ok=False)
    results = {}
    for data in (load_hypersim(), kitti_input()):
        domain = data["name"]
        path = args.out/domain
        path.mkdir()
        results[domain] = run_domain(path,data,solve)
        print(domain,results[domain]["metrics"],flush=True)
    (args.out/"manifest.json").write_text(json.dumps(dict(
        code="D011",status="completed",baseline="D009 two-view outputs; D010 masks only",
        mask="D010 strict released or D009 remaining yellow; other depths fixed",
        selection="cheapest path anchor per direction; score actual 50% movement; no opposite view votes",
        thresholds=dict(depth_match=DEPTH_MATCH,margin=MARGIN,occlusion=OCCLUSION,roundtrip_px=CYCLE_PX,
                        move_fraction=MOVE_FRACTION),
        script_sha256=sha(Path(__file__)),results=results),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
