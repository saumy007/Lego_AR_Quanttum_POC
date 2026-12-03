# Draws the simulated labels back onto the pictures so YOU can check them by eye before training.
#   ../../.venv/bin/python preview_sim.py test20        -> dataset_sim/test20_preview/sheet.jpg
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else "test20"
root = HERE / "dataset_sim" / name
# data.yaml lines look like "  3: blue_brick_2x4" (no yaml library needed)
classes = {int(k): v for k, v in re.findall(r"^\s+(\d+): (\S+)$", (root / "data.yaml").read_text(), re.M)}

tiles = []
all_imgs = sorted((root / "images").glob("*/*.jpg"))
step = max(1, len(all_imgs) // 12)  # 12 pictures spread over the whole set, not just the first ones
for img_path in all_imgs[::step][:12]:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    lab = root / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    for line in lab.read_text().split("\n"):
        if not line.strip():
            continue
        c, xc, yc, bw, bh = line.split()
        x1, y1 = int((float(xc) - float(bw) / 2) * w), int((float(yc) - float(bh) / 2) * h)
        x2, y2 = int((float(xc) + float(bw) / 2) * w), int((float(yc) + float(bh) / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 45, 212), 2)
        cv2.putText(img, classes[int(c)], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(cv2.resize(img, (480, 480)))

while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
out = root.parent / f"{name}_preview"
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "sheet.jpg"), np.vstack(rows))
print("wrote", out / "sheet.jpg")
