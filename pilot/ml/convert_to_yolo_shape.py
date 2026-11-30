# Converts the COCO datasets to YOLO format with SHAPE + GRID classes (no colour), using class_mapping_shape.csv.
# Result: ml/dataset_shape/{images,labels}/{train,val,test}/ and ml/dataset_shape/data.yaml
# Images are symlinked, so this uses almost no disk space. The old ml/dataset (24 colour classes) is not touched.
import csv, json, os, shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "lego_images"
OUT = HERE / "dataset_shape"
DATASETS = ["LEGO Detection final.v1i.coco", "Lego.v3i.coco", "legoblokjes_v2.v1i.coco",
            "LEGO sorter prelimenary dataset.v11-last-try.coco", "DECCv3.v12-23-lego-small.coco",
            "Lego detection.v4i.coco"]
SPLITS = {"train": "train", "valid": "val", "test": "test"}
MIN_BOXES = 30  # classes with fewer train boxes than this are reported (not removed)

rows = list(csv.DictReader(open(HERE / "class_mapping_shape.csv")))
rule = {(r["dataset"], r["source_class"]): r for r in rows}

# LEGO sorter: the file name starts with the part number of the piece that was photographed
# (3022_2x2_Sheet_10.png ...). The class "3003_2x2_Block" was used as a catch-all: ~340 of its 475 train boxes are
# other pieces (2x2 plates, 2x3 bricks, a tyre ...). Rule: trust the file name. A numbered class that disagrees
# with the file name is relabelled to the file-name part; images named "LEGO..." hold mixed pieces -> dropped.
SORTER = "LEGO sorter prelimenary dataset.v11-last-try.coco"
sorter_part = {r["source_class"].split("_")[0]: r["source_class"] for r in rows
               if r["dataset"] == SORTER and r["source_class"][0].isdigit()}
relabelled = {"changed": 0, "dropped": 0}
class_names = sorted({r["target_class"] for r in rows if r["action"] == "keep"
                      and r["dataset"] in DATASETS})
class_id = {n: i for i, n in enumerate(class_names)}

if OUT.exists():
    shutil.rmtree(OUT)

per_split = {}
per_class = Counter()
per_class_ds = {}
skipped_images = 0
for dataset in DATASETS:
    tag = dataset.split(".")[0].replace(" ", "_")
    for coco_split, split in SPLITS.items():
        src_dir = ROOT / dataset / coco_split
        coco = json.load(open(src_dir / "_annotations.coco.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        boxes = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a)
        st = per_split.setdefault(split, [0, 0])
        for im in coco["images"]:
            W, H = im["width"], im["height"]
            lines, dropped = [], 0
            for a in boxes.get(im["id"], []):
                src = names[a["category_id"]]
                if dataset == SORTER and src[0].isdigit() and src.split("_")[0] != im["file_name"].split("_")[0]:
                    pre = im["file_name"].split("_")[0]
                    if pre in sorter_part:
                        src = sorter_part[pre]; relabelled["changed"] += 1
                    else:
                        relabelled["dropped"] += 1
                        dropped += 1
                        continue
                r = rule[(dataset, src)]
                if r["action"] != "keep":
                    dropped += 1
                    continue
                x, y, w, h = a["bbox"]
                cid = class_id[r["target_class"]]
                lines.append(f"{cid} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
                if split == "train":
                    per_class[r["target_class"]] += 1
                    per_class_ds.setdefault(r["target_class"], Counter())[tag] += 1
            if dropped and not lines:
                # An image whose pieces are all unlabelled classes would teach "this piece is background".
                skipped_images += 1
                continue
            stem = f"{tag}__{Path(im['file_name']).stem}"
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            os.symlink((src_dir / im["file_name"]).resolve(), OUT / "images" / split / f"{stem}{Path(im['file_name']).suffix}")
            st[0] += 1
            st[1] += len(lines)

yaml = [f"path: {OUT}", "train: images/train", "val: images/val", "test: images/test", "names:"]
yaml += [f"  {i}: {n}" for i, n in enumerate(class_names)]
(OUT / "data.yaml").write_text("\n".join(yaml) + "\n")

print("sorter boxes relabelled from the file name:", relabelled["changed"], "| dropped (mixed 'LEGO' images):", relabelled["dropped"])
print(f"{len(class_names)} classes; skipped {skipped_images} images that only contained dropped classes")
for split, (n_img, n_box) in per_split.items():
    print(f"{split:5s} {n_img:6d} images {n_box:6d} boxes")
print("\ntrain boxes per class (and which datasets they come from):")
for n in class_names:
    flag = "  <-- few" if per_class[n] < MIN_BOXES else ""
    print(f"  {n:16s} {per_class[n]:5d}  {dict(per_class_ds.get(n, {}))}{flag}")
