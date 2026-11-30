# Visual check only. Reads the existing COCO boxes and draws them on a few images.
# It writes pictures into ml/preview/ and never touches the dataset folders.
import csv, json, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "lego_images"
OUT = HERE / "preview"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)

# Datasets to check, and how many images to draw from each.
DATASETS = [
    "LEGO Detection final.v1i.coco",
    "Lego.v3i.coco",
    "Lego Shape.v1-shape.coco",
    "LEGO Cataloger Piece Detector.v1i.coco",
]
PER_DATASET = 12
SHEET_SIZE = 6  # images on the contact sheet

# (dataset, source class) -> target class name from the mapping table.
target = {}
for r in csv.DictReader(open(HERE / "class_mapping.csv")):
    target[(r["dataset"], r["source_class"])] = r["target_class"] or "(" + r["action"] + ")"

# One colour per class name, so the same class always has the same colour.
PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
           "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#9a6324"]
def colour_for(name: str) -> str:
    return PALETTE[sum(map(ord, name)) % len(PALETTE)]

def draw_one(dataset: str, split_dir: Path, image: dict, annotations: list, names: dict) -> Image.Image:
    img = Image.open(split_dir / image["file_name"]).convert("RGB")
    d = ImageDraw.Draw(img)
    for a in annotations:
        x, y, w, h = a["bbox"]  # COCO: top-left corner, then width and height, in pixels
        label = target[(dataset, names[a["category_id"]])]
        c = colour_for(label)
        d.rectangle([x, y, x + w, y + h], outline=c, width=4)
        d.text((x + 4, max(0, y - 26)), label, fill=c, font=FONT, stroke_width=2, stroke_fill="black")
    return img

random.seed(0)  # same sample every run
for dataset in DATASETS:
    split_dir = ROOT / dataset / "train"
    coco = json.load(open(split_dir / "_annotations.coco.json"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    # only images that actually have boxes
    candidates = [im for im in coco["images"] if im["id"] in by_image]
    picked = random.sample(candidates, min(PER_DATASET, len(candidates)))

    out_dir = OUT / dataset.split(".")[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    drawn = []
    for i, im in enumerate(picked):
        pic = draw_one(dataset, split_dir, im, by_image[im["id"]], names)
        pic.save(out_dir / f"{i:02d}.jpg", quality=85)
        drawn.append(pic)

    # Contact sheet: SHEET_SIZE images in a 3-column grid, each shrunk to 640 px wide.
    thumbs = []
    for pic in drawn[:SHEET_SIZE]:
        pic.thumbnail((640, 640))
        thumbs.append(pic)
    cols, rows = 3, (len(thumbs) + 2) // 3
    sheet = Image.new("RGB", (cols * 640, rows * 640), "#222")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 640, (i // cols) * 640))
    sheet.save(OUT / f"sheet_{dataset.split('.')[0].replace(' ', '_')}.jpg", quality=85)
    print(dataset, "->", len(drawn), "images")
