"""Joint VGGT-Omega reconstruction of four RGBs from one pilot scene."""
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch

project = Path('/home/hlee221212/works/gradresearch/vggt_sam_tag')
sys.path.insert(0, str(project/'third_party/vggt-omega'))
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

data = Path(sys.argv[3]) if len(sys.argv) > 3 else Path('results/B001-inputs-001/data')
out = Path(sys.argv[1])
out.mkdir(parents=True)
scene = sys.argv[2]
rows = [r for r in json.loads((data/'manifest.json').read_text()) if r['scene']==scene]
assert len(rows)==4
images = []
for row in rows:
    source = data/row['rgb']['path']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['rgb']['sha256']
    rgb = cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
    images.append(cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA))
rgb = np.stack(images)
checkpoint = project/'models/vggt_omega/vggt_omega_1b_512.pt'
model = VGGTOmega().eval()
model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True))
model.cuda()
torch.cuda.reset_peak_memory_stats()
start = time.monotonic()
with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
    prediction = model(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255)
    extrinsics, intrinsics = encoding_to_camera(prediction['pose_enc'],prediction['images'].shape[-2:])
depth = prediction['depth'][0,...,0].float().cpu().numpy()
ext = extrinsics[0].float().cpu().numpy()
k = intrinsics[0].float().cpu().numpy()
confidence = prediction['depth_conf'][0].float().cpu().numpy().reshape(depth.shape)
assert depth.shape==rgb.shape[:3] and np.isfinite(depth).all() and (depth>0).all()
clouds = []
dtype = np.dtype([(s,'<f4') for s in 'xyz']+[(s,'u1') for s in ('red','green','blue')])
for i in range(len(rows)):
    h,w = depth[i].shape
    y,x = np.indices((h,w))
    ray = np.stack((x,y,np.ones_like(x)),-1) @ np.linalg.inv(k[i]).T
    camera_points = ray*depth[i,...,None]
    world = (camera_points-ext[i,:,3]) @ np.linalg.inv(ext[i,:,:3]).T
    assert np.isfinite(world).all()
    vertices = np.empty(h*w,dtype=dtype)
    for j,s in enumerate('xyz'):
        vertices[s] = world[...,j].ravel()
    for j,s in enumerate(('red','green','blue')):
        vertices[s] = rgb[i,...,j].ravel()
    clouds.append(vertices)
vertices = np.concatenate(clouds)
header = ('ply\nformat binary_little_endian 1.0\n'
          f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n'
          'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
path = out/f'{scene}.ply'
with path.open('xb') as stream:
    stream.write(header)
    vertices.tofile(stream)
assert path.stat().st_size==len(header)+vertices.nbytes
np.savez_compressed(out/'predictions.npz',rgb=rgb,depth=depth,intrinsics=k,extrinsics=ext,confidence=confidence)
with checkpoint.open('rb') as stream:
    sha = hashlib.file_digest(stream,'sha256').hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(model='VGGT-Omega',checkpoint_sha256=sha,
    gpu=torch.cuda.get_device_name(),context='host outside sandbox',precision='bfloat16 autocast',
    input_hw=[384,512],frames=rows,mode='four frames from one scene in one forward pass',
    coordinates='joint predicted world frame, model relative scale',
    limitation='VGGT-Omega relative scale',
    vertices=len(vertices),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
    elapsed_seconds=time.monotonic()-start,ply=str(path)),indent=2))
print(path,len(vertices),flush=True)
