"""Download the fixed scene-level Hypersim pilot split."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

REV = "1b10f85c2774bf9653b3b5492d521152fa8946af"
BASE = f"https://huggingface.co/datasets/ritianyu/Hypersim/resolve/{REV}"
SPLIT = {
    "train": ["ai_001_001", "ai_001_002", "ai_001_003", "ai_001_004"],
    "val": ["ai_001_005"],
    "test": ["ai_001_006", "ai_001_007"],
}
FRAMES = (0, 10, 20, 30)


def fetch(item):
    split, scene, index = item
    result = dict(split=split, scene=scene, frame=index)
    for key, directory, suffix in (
        ("rgb", "final_preview", "tonemap.jpg"),
        ("depth", "geometry_hdf5", "depth_meters_plane.npz"),
    ):
        relative = f"{scene}/images/scene_cam_00_{directory}/frame.{index:04}.{suffix}"
        url = f"{BASE}/{relative}"
        local = root / relative
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=45) as response:
                        data = response.read()
                    local.write_bytes(data)
                    break
                except OSError:
                    if attempt == 2:
                        raise
        result[key] = dict(path=relative, url=url, sha256=hashlib.sha256(local.read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    jobs = [(split, scene, index) for split, scenes in SPLIT.items()
            for scene in scenes for index in FRAMES]
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(fetch, jobs))
    (root / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Fetched {len(records)} RGB and depth pairs.", flush=True)
