"""Re-run find_objects.py on every image listed in images/exemplars.json.

exemplars.json maps an image file name to its example boxes (x, y, w, h in original pixels),
plus optional extra command-line options:
  {"photo.jpg": {"boxes": {"apple": [410, 620, 180, 170], "orange": [900, 600, 190, 190]}, "args": []}}
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = json.loads((HERE / "images" / "exemplars.json").read_text())
for image, s in spec.items():
    cmd = [sys.executable, str(HERE / "find_objects.py"), "--image", str(HERE / "images" / image),
           "--out", str(HERE / "output")]
    for name, box in s["boxes"].items():
        cmd += ["--exemplar", f"{name}={','.join(str(v) for v in box)}"]
    cmd += s.get("args", [])
    print(image, end=": ", flush=True)
    subprocess.run(cmd, check=True)
