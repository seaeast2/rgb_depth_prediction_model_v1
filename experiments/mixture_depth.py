"""Train geometry-agnostic pixel depth readers on frozen InfiniDepth features."""
import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/"results/infinidepth-pilot-001"
sys.path.insert(0,str(PILOT/"upstream"))
from InfiniDepth.model.model import InfiniDepth
HW=(384,512); SEEDS=(17,29,43); STEPS=800; BATCH=1024
JUMP=np.log(1.15)

def savej(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")

def load_data(root, model, cache):
 manifest=json.loads((root/"manifest.json").read_text()); frames=[]
 for i,row in enumerate(manifest):
  rgbfile=root/row["rgb"]["path"]; depfile=root/row["depth"]["path"]
  assert hashlib.sha256(rgbfile.read_bytes()).hexdigest()==row["rgb"]["sha256"]
  assert hashlib.sha256(depfile.read_bytes()).hexdigest()==row["depth"]["sha256"]
  rgb=cv2.cvtColor(cv2.imread(str(rgbfile)),cv2.COLOR_BGR2RGB)
  with np.load(depfile) as z: dep=np.squeeze(z["data"]).astype(np.float32)
  assert dep.shape==rgb.shape[:2]
  valid=np.isfinite(dep)&(dep>=.1)&(dep<=80)
  edge=np.zeros_like(valid)
  # Mark both pixels of every depth-discontinuous valid neighbor pair.
  for axis,(a,b,m) in enumerate(((dep[:,:-1],dep[:,1:],valid[:,:-1]&valid[:,1:]),(dep[:-1],dep[1:],valid[:-1]&valid[1:]))):
   q=m&(np.maximum(a,b)>1.15*np.minimum(a,b))
   if axis==0: edge[:,:-1]|=q; edge[:,1:]|=q
   else: edge[:-1]|=q; edge[1:]|=q
  image=cv2.resize(rgb,HW[::-1],interpolation=cv2.INTER_AREA)
  x=torch.from_numpy(image.copy()).cuda().permute(2,0,1)[None].float()/255
  feature_file=cache/f"{i}.pt"
  if feature_file.exists(): dino,cnn=torch.load(feature_file,map_location="cuda",weights_only=False)
  else:
   with torch.inference_mode():
    dino=model.pretrained.get_intermediate_layers((x-model._mean)/model._std,n=[model.model_config["layer_idxs"][-1]],reshape=True)[0].float()
    cnn=model.basic_encoder(2*x-1).float()
   torch.save((dino.cpu(),cnn.cpu()),feature_file)
  frames.append(dict(row=row,depth=dep,valid=valid,edge=edge,dino=dino,cnn=cnn,rgb=rgb))
 return frames

def sample(feat,idx,shape):
 h,w=shape; y=idx//w; x=idx%w
 grid=torch.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1)
 return F.grid_sample(feat,grid[None,None],align_corners=False)[0,:,0].T

class Head(nn.Module):
 def __init__(self,dim,k):
  super().__init__(); self.body=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,k*3))
  self.k=k
 def forward(self,x):
  raw=self.body(x).reshape(-1,self.k,3)
  mu=raw[:,:,0]; scale=F.softplus(raw[:,:,1])+0.01; weight=raw[:,:,2].softmax(-1)
  return mu,scale,weight
def density(t,mu,b,p):
 return torch.logsumexp(torch.log(p.clamp_min(1e-12))-(t[:,None]-mu).abs()/b-torch.log(2*b),dim=-1)
def predict(head,x,kind):
 mu,b,p=head(x)
 if kind=="E1": return mu[:,0],None
 if kind=="E4": return (p*mu).sum(-1), (mu,b,p)
 grid=torch.stack([mu,mu],-1)
 scores=density(mu.reshape(-1),mu.reshape(-1,head.k),b.repeat_interleave(head.k,0),p.repeat_interleave(head.k,0)).reshape(-1,head.k)
 selected=scores.argmax(-1)
 return mu.gather(1,selected[:,None]).squeeze(1),(mu,b,p)

def make_input(frame,indices):
 h,w=frame["depth"].shape; dev=indices.device
 y=indices//w;x=indices%w
 xy=torch.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1)
 return torch.cat((sample(frame["dino"],indices,(h,w)),sample(frame["cnn"],indices,(h,w)),xy),-1)

def predict_batch(head,frame,idx,kind):
 x=make_input(frame,idx); mu,b,p=head(x)
 if kind=="E1": return mu[:,0],mu,b,p
 scores=(p[:,None,:]*torch.exp(-torch.abs(mu[:,:,None]-mu[:,None,:])/b[:,None,:])/(2*b[:,None,:])).sum(-1)
 selected=scores.argmax(-1)
 if kind=="E4": return (p*mu).sum(-1),mu,b,p
 return mu.gather(1,selected[:,None]).squeeze(1),mu,b,p

def eval_model(head,frames,kind,save=None):
 rows=[]
 with torch.no_grad():
  for f in frames:
   dep=f["depth"]; valid=f["valid"]; edge=f["edge"]; idx=torch.arange(dep.size,device="cuda")
   pred=[]; mus=[]; probs=[]
   for part in idx.split(8192):
    q,m,b,p=predict_batch(head,f,part,kind); pred.append(q);mus.append(m);probs.append(p)
   pred=torch.cat(pred).reshape(dep.shape).cpu().numpy().clip(np.log(.1),np.log(80))
   pred=np.exp(pred); err=np.abs(pred-dep)
   edge_pairs=[]
   for axis,(a,b,va,vb,pa,pb) in enumerate(((dep[:,:-1],dep[:,1:],valid[:,:-1],valid[:,1:],pred[:,:-1],pred[:,1:]),(dep[:-1],dep[1:],valid[:-1],valid[1:],pred[:-1],pred[1:]))):
    mask=va&vb&(np.maximum(a,b)>1.15*np.minimum(a,b))
    edge_pairs.append((a[mask],b[mask],pa[mask],pb[mask]))
   gt=np.concatenate([q[0] for q in edge_pairs]); other=np.concatenate([q[1] for q in edge_pairs])
   p0=np.concatenate([q[2] for q in edge_pairs]);p1=np.concatenate([q[3] for q in edge_pairs])
   near=np.minimum(gt,other); far=np.maximum(gt,other)
   mid=((p0>near+.25*(far-near))&(p0<near+.75*(far-near)))|((p1>near+.25*(far-near))&(p1<near+.75*(far-near)))
   correct=(abs(p0-gt)<abs(p0-other)) & (abs(p1-other)<abs(p1-gt))
   rows.append(dict(scene=f["row"]["scene"],frame=f["row"]["frame"],abs_rel=float((err[valid]/dep[valid]).mean()),mae=float(err[valid].mean()),interior_mae=float(err[valid&~edge].mean()),edge_mae=float(err[edge].mean()),midpoint_rate=float(mid.mean()),surface_assignment=float(correct.mean()),edge_pairs=len(gt)))
   if save:
    save.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(save/f"{f['row']['scene']}-{f['row']['frame']:04}.npz",rgb=f["rgb"],gt=dep,pred=pred,valid=valid,edge=edge)
 return rows

def run():
 ap=argparse.ArgumentParser();ap.add_argument("run_dir",type=Path);args=ap.parse_args()
 out=args.run_dir/"run";out.mkdir(parents=True)
 cache=out/"features";cache.mkdir()
 torch.backends.cuda.matmul.allow_tf32=True
 model=InfiniDepth(model_path=str(PILOT/"infinidepth.ckpt")).eval().requires_grad_(False)
 frames=load_data(args.run_dir/"data",model,cache)
 del model;torch.cuda.empty_cache()
 splits={s:[f for f in frames if f["row"]["split"]==s] for s in ("train","val","test")}
 report=[]; rngbase=np.random.SeedSequence()
 for kind,k in (("E1",1),("E2",1),("E3",2)):
  for seed in (17,29,43):
   torch.manual_seed(seed); rng=np.random.default_rng(seed)
   head=Head(frames[0]["dino"].shape[1]+frames[0]["cnn"].shape[1]+2,k).cuda()
   with torch.no_grad():
    if k==2: head.body[-1].bias[0]=-.4;head.body[-1].bias[3]=.4
    head.body[-1].bias[1::3]=-1
   opt=torch.optim.AdamW(head.parameters(),lr=.001);best=float("inf");state=None;history=[]
   for step in range(1,801):
    f=splits["train"][rng.integers(len(splits["train"]))];valid=np.flatnonzero(f["valid"]);edges=np.flatnonzero(f["edge"])
    idx=np.r_[rng.choice(valid,512),rng.choice(edges if len(edges) else valid,512)]
    ids=torch.as_tensor(idx,device="cuda"); t=torch.from_numpy(np.log(f["depth"].ravel()[idx])).cuda()
    x=make_input(f,ids);mu,b,p=head(x)
    loss=F.l1_loss(mu[:,0],t) if kind=="E1" else -density(t,mu,b,p).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if step%200==0:
     val=eval_model(head,splits["val"],kind)
     score=float(np.mean([r["edge_mae"] for r in val]))
     history.append(dict(step=step,val_edge_mae=score))
     if score<best: best=score;state={a:b.detach().cpu().clone() for a,b in head.state_dict().items()}
   head.load_state_dict(state)
   checkpoint_dir=out/f"{kind}-seed{seed}";checkpoint_dir.mkdir(parents=True)
   torch.save(dict(state_dict=state,kind=kind,seed=seed,history=history),checkpoint_dir/"head.pt")
   print(kind,seed,"completed",flush=True)
   pred_dir=out/f"{kind}-seed{seed}"/"predictions";pred_dir.mkdir(parents=True)
   rows=eval_model(head,splits["test"],kind,pred_dir)
   d=dict(method=kind,seed=seed,best_val_edge_mae=best,history=history,frames=rows)
   savej(pred_dir.parent/"metrics.json",d);report.append(d)
   if kind=="E3":
    for decode in ("E4",):
     rr=eval_model(head,splits["test"],decode,out/f"{decode}-seed{seed}"/"predictions")
     report.append(dict(method=decode,seed=seed,frames=rr))
 (out/"summary.json").write_text(json.dumps(report,indent=2))
 with (out/"metrics.csv").open("w") as f:
  w=csv.writer(f);w.writerow(("method","seed","scene","frame","abs_rel","mae","edge_mae","interior_mae","midpoint_rate","surface_assignment"))
  for r in report:
   for x in r.get("frames",[]): w.writerow([r["method"],r["seed"],x["scene"],x["frame"],x["abs_rel"],x["mae"],x["edge_mae"],x["interior_mae"],x["midpoint_rate"],x["surface_assignment"]])
 print("completed",len(report),"evaluations",torch.cuda.get_device_name(),flush=True)
if __name__=="__main__":run()
