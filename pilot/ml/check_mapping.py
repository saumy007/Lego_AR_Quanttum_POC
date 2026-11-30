# Reads class_mapping.csv and the COCO json files, and prints how many boxes
# each final class would get. It changes nothing; it only checks the table.
import csv, json, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "lego_images"
rows = list(csv.DictReader(open(Path(__file__).with_name("class_mapping.csv"))))
rule = {(r["dataset"], r["source_class"]): r for r in rows}

final = collections.Counter()      # target_class -> boxes
sources = collections.defaultdict(set)
other = collections.Counter()      # action -> boxes (shape_only / drop)
for dataset in sorted({r["dataset"] for r in rows}):
    for split in ("train", "valid", "test"):
        coco = json.load(open(ROOT / dataset / split / "_annotations.coco.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        for ann in coco["annotations"]:
            r = rule[(dataset, names[ann["category_id"]])]   # KeyError = unmapped class
            if r["action"] == "keep":
                final[r["target_class"]] += 1
                sources[r["target_class"]].add(dataset.split(".")[0])
            else:
                other[r["action"]] += 1

print(f"{len(final)} final classes, {sum(final.values())} boxes\n")
for i, (cls, n) in enumerate(sorted(final.items())):
    print(f"{i:2d}  {cls:22s} {n:5d}   from: {', '.join(sorted(sources[cls]))}")
print("\nnot in the full-class set:", dict(other))
