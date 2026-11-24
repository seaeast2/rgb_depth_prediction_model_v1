"""Recover precisely the four RGB inputs recorded in C001."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

from dino_depth_probe.fetch import BASE, FRAMES
import hashlib


ROOT = Path(__file__).resolve().parents[1]
C001 = ROOT / "results/C001-confidence-error-001/manifest.json"
OUTPUT = ROOT / "results/D006-joint-four-view-001/rgb_inputs"


def fetch(frame, expected):
    relative = f"ai_001_001/images/scene_cam_00_final_preview/frame.{frame:04d}.tonemap.jpg"
    sha = expected["results/B001-inputs-001/data/" + relative]
    local = OUTPUT / relative
    url = f"{BASE}/{relative}"
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        with urlopen(url, timeout=40) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"RGB hash differs from C001 for {relative}")
        with local.open("xb") as file:
            file.write(data)
    assert hashlib.sha256(local.read_bytes()).hexdigest() == sha
    return dict(scene="ai_001_001", split="train", frame=frame,
                rgb=dict(path=relative, url=url, sha256=sha))


if __name__ == "__main__":
    expected = json.loads(C001.read_text())["source_hashes"]
    with ThreadPoolExecutor(max_workers=4) as workers:
        rows = list(workers.map(lambda frame: fetch(frame, expected), FRAMES))
    (OUTPUT / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("Four RGBs matched C001 SHA-256.", flush=True)
