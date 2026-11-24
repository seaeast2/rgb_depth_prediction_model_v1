"""Export the eight Hypersim test RGBs using single-image VGGT-Omega."""
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

project = Path('/home/hlee221212/works/gradresearch/vggt_sam_tag')
sys.path.insert(0, str(project/'third_party/vggt-omega'))
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

data = Path('results/dino-depth-probe-001/data')
out = Path(sys.argv[1])
out.mkdir(parents=True)
checkpoint = project/'models/vggt_omega/vggt_omega_1b_512.pt'
model = VGGTOmega().eval()
model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True))
model.cuda()
records = []
for row in json.loads((data/'manifest.json').read_text()):
    if row['split'] != 'test':
        continue
    source = data/row['rgb']['path']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == row['rgb']['sha256']
    rgb = cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA)
    image = torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
    with torch.inference_mode():
        pred = model(image)
        ext,k = encoding_to_camera(pred['pose_enc'],pred['images'].shape[-2:])
    depth = pred['depth'][0,0,...,0].float().cpu().numpy()
    intrinsics = k[0,0].float().cpu().numpy()
    assert depth.shape == rgb.shape[:2] and np.isfinite(depth).all() and (depth>0).all()
    y,x = np.indices(depth.shape)
    ray = np.stack((x,y,np.ones_like(x)),-1) @ np.linalg.inv(intrinsics).T
    xyz = ray*depth[...,None]
    name = f"{row['scene']}-{row['frame']:04}"
    dtype = np.dtype([(s,'<f4') for s in 'xyz']+[(s,'u1') for s in ('red','green','blue')])
    vertices = np.empty(depth.size,dtype=dtype)
    for i,s in enumerate('xyz'):
        vertices[s] = xyz[...,i].ravel()
    for i,s in enumerate(('red','green','blue')):
        vertices[s] = rgb[...,i].ravel()
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {depth.size}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()
    path = out/f'{name}.ply'
    with path.open('xb') as stream:
        stream.write(header)
        vertices.tofile(stream)
    assert path.stat().st_size == len(header)+vertices.nbytes
    np.savez_compressed(out/f'{name}.npz',rgb=rgb,depth=depth,intrinsics=intrinsics,extrinsics=ext[0,0].float().cpu().numpy())
    records.append(dict(sample=name,vertices=depth.size,rgb_sha256=row['rgb']['sha256'],ply=str(path)))
    print(name,flush=True)
with checkpoint.open('rb') as stream:
    sha = hashlib.file_digest(stream,'sha256').hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(model='VGGT-Omega',checkpoint_sha256=sha,
    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),context='host outside sandbox',
    input_hw=[384,512],mode='single RGB per inference',coordinates='per-image camera coordinates; model-relative scale',
    frames=records),indent=2))
