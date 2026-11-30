# Converts the COCO datasets to YOLO format using class_mapping.csv.
# Result: ml/dataset/{images,labels}/{train,val,test}/ and ml/dataset/data.yaml
# Images are symlinked (not copied), so this uses almost no disk space.
import csv, json, os, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "lego_images"
OUT = HERE / "dataset"

# Only these datasets go into the 24-class set. The shape-only ones stay out.
DATASETS = ["LEGO Detection final.v1i.coco", "Lego.v3i.coco"]
# Roboflow calls the validation split "valid"; YOLO's convention is "val".
SPLITS = {"train": "train", "valid": "val", "test": "test"}

# 1. Read the mapping table. Only rows with action "keep" become classes.
rows = list(csv.DictReader(open(HERE / "class_mapping.csv")))
rule = {(r["dataset"], r["source_class"]): r for r in rows}
# Sorting makes the ids stable: the same table always gives the same numbers.
class_names = sorted({r["target_class"] for r in rows if r["action"] == "keep"})
class_id = {name: i for i, name in enumerate(class_names)}

# 2. Start from an empty output folder (it only holds links and text files).
if OUT.exists():
    shutil.rmtree(OUT)

counts = {}  # (split) -> [images, boxes]
for dataset in DATASETS:
    tag = dataset.split(".")[0].replace(" ", "_")  # prefix, so file names cannot collide
    for coco_split, split in SPLITS.items():
        src_dir = ROOT / dataset / coco_split
        coco = json.load(open(src_dir / "_annotations.coco.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}

        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # Group the boxes by the image they belong to.
        boxes = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a)

        stats = counts.setdefault(split, [0, 0])
        for im in coco["images"]:
            W, H = im["width"], im["height"]
            lines = []
            for a in boxes.get(im["id"], []):
                r = rule[(dataset, names[a["category_id"]])]
                if r["action"] != "keep":
                    continue  # parent classes and shape-only classes are skipped
                x, y, w, h = a["bbox"]  # COCO: top-left corner + size, in pixels
                # YOLO: centre + size, as fractions of the image (0 to 1).
                xc, yc = (x + w / 2) / W, (y + h / 2) / H
                wn, hn = w / W, h / H
                lines.append(f"{class_id[r['target_class']]} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            stem = f"{tag}__{Path(im['file_name']).stem}"
            suffix = Path(im["file_name"]).suffix
            # The label file has the same name as the image, with .txt.
            # An image with no kept boxes gets an empty file: a "nothing here" example.
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            os.symlink((src_dir / im["file_name"]).resolve(), img_dir / f"{stem}{suffix}")
            stats[0] += 1
            stats[1] += len(lines)

# 3. data.yaml tells YOLO where the images are and what each class id means.
yaml = [f"path: {OUT}", "train: images/train", "val: images/val", "test: images/test", "names:"]
yaml += [f"  {i}: {n}" for i, n in enumerate(class_names)]
(OUT / "data.yaml").write_text("\n".join(yaml) + "\n")

print(f"{len(class_names)} classes")
for split, (n_img, n_box) in counts.items():
    print(f"{split:5s} {n_img:5d} images {n_box:6d} boxes")
