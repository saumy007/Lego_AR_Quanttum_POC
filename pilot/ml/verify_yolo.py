# Reads the YOLO label files back (not the COCO files) and draws them on images.
# If the converter shifted or mislabelled anything, it shows up here.
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DATASET = Path(__file__).resolve().parent / "dataset"
OUT = Path(__file__).resolve().parent / "preview_yolo"
OUT.mkdir(exist_ok=True)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)

# Class names come from data.yaml lines like "  5: blue_brick_2x4".
names = {}
for line in open(DATASET / "data.yaml"):
    if line.startswith("  ") and ":" in line:
        k, v = line.strip().split(": ")
        names[int(k)] = v

random.seed(1)
tiles = []
for tag in ("LEGO_Detection_final", "Lego"):
    imgs = sorted((DATASET / "images" / "train").glob(f"{tag}__*"))
    for path in random.sample(imgs, 3):
        img = Image.open(path).convert("RGB")
        W, H = img.size
        d = ImageDraw.Draw(img)
        label_file = DATASET / "labels" / "train" / (path.stem + ".txt")
        for line in label_file.read_text().splitlines():
            c, xc, yc, w, h = line.split()
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H  # back to pixels
            d.rectangle([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], outline="#ff3030", width=4)
            d.text((xc - w / 2 + 4, max(0, yc - h / 2 - 26)), names[int(c)], fill="#ff3030",
                   font=FONT, stroke_width=2, stroke_fill="black")
        img.thumbnail((640, 640))
        tiles.append(img)

sheet = Image.new("RGB", (3 * 640, 2 * 640), "#222")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % 3) * 640, (i // 3) * 640))
sheet.save(OUT / "sheet.jpg", quality=85)
print("saved", OUT / "sheet.jpg")
