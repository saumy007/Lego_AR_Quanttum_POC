# Builds class_mapping_shape.csv: every source class -> a "shape + grid" class (no colour),
# e.g. brick_2x4, plate_1x6, slope_2x4. Colour is decided by a separate step later.
# Run:  python build_shape_mapping.py     (reads the old class_mapping.csv, writes class_mapping_shape.csv)
# Grid is always written short side first: 2x4, never 4x2.
import csv, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []  # dataset, source_class, action, target_class, colour, status, note


def grid(a, b):
    a, b = sorted((int(a), int(b)))
    return f"{a}x{b}"


def add(ds, src, target, colour="", status="sure", note=""):
    rows.append([ds, src, "keep" if target else "drop", target, colour, status, note])


# 1. Detection final + Lego.v3i: reuse the old table (its shape / grid columns already exist).
for r in csv.DictReader(open(HERE / "class_mapping.csv")):
    if r["dataset"] not in ("LEGO Detection final.v1i.coco", "Lego.v3i.coco"):
        continue
    if r["action"] != "keep":
        add(r["dataset"], r["source_class"], "", note=r["note"] or "parent class with 0 boxes")
        continue
    g = r["grid"]
    add(r["dataset"], r["source_class"], r["shape"] if g == "na" else f"{r['shape']}_{g}", r["colour"],
        note=r["note"])

# 2. legoblokjes_v2: "Brick_2x3" -> brick_2x3 (all pieces are tall bricks, mixed colours, blue-tinted light).
DS = "legoblokjes_v2.v1i.coco"
for src in ("Brick_1x1", "Brick_1x2", "Brick_1x3", "Brick_1x4", "Brick_2x2", "Brick_2x3", "Brick_2x4"):
    a, b = re.search(r"(\d)x(\d)", src).groups()
    add(DS, src, f"brick_{grid(a, b)}", note="colour varies per box; photo has a blue colour cast")

# 3. LEGO sorter: LEGO part names. Block / Brick = brick, Sheet / Plate = plate, Tile = tile.
DS = "LEGO sorter prelimenary dataset.v11-last-try.coco"
KIND = {"Block": "brick", "Brick": "brick", "Sheet": "plate", "Plate": "plate", "Tile": "tile"}
SORTER = ["11212_3x3_Sheet", "2431_1x4_Tile", "2456_2x6_Block", "26603_2x3_Tile", "3001_2x4_Block", "3002_2x3_Block",
          "3003_2x2_Block", "3004_1x2_Brick", "3005_1x1_Brick", "3006_2x10_Block", "3007_2x8_Block", "3008_1x8_Brick",
          "3009_1x6_Brick", "3010_1x4_Brick", "3020_2x4_Sheet", "3021_2x3_Sheet", "3022_2x2_Sheet", "3023_1x2_Plate",
          "3024_1x1_Plate", "3030_4x10_Sheet", "3031_4x4_Sheet", "3032_4x6_Sheet", "3034_2x8_Sheet", "3035_4x8_Sheet",
          "3068_2x2_Tile", "3069_1x2_Tile", "3070_1x1_Tile", "3460_1x8_Plate", "3622_1x3_Brick", "3623_1x3_Plate",
          "3666_1x6_Plate", "3710_1x4_Plate", "3795_2x6_Sheet", "3832_2x10_Sheet", "4162_1x8_Tile", "4477_1x10_Plate",
          "6111_1x10_Brick", "63864_1x3_Tile", "6636_1x6_Tile", "87079_2x4_Tile"]
for src in SORTER:
    part, size, kind = src.split("_")
    a, b = size.split("x")
    add(DS, src, f"{KIND[kind]}_{grid(a, b)}", status="check", note="type taken from the part-name suffix")
add(DS, "LEGO", "", note="parent class")
add(DS, "rest", "", note="unknown pieces")

# 4. DECCv3 (greyscale): code = length-width-height. Last digit 0 = plate (flat), 1 = brick (tall).
#    Checked on sample crops of every class (flat vs tall pieces).
DS = "DECCv3.v12-23-lego-small.coco"
for code in ["10-1-0", "10-2-0", "2-1-0", "2-1-1", "2-2-0", "2-2-1", "3-2-0", "3-2-1", "4-1-0", "4-1-1", "4-2-0", "4-2-1",
             "6-1-0", "6-1-1", "6-2-0", "6-2-1", "6-4-0", "8-1-0", "8-1-1", "8-2-0"]:
    L, W, H = code.split("-")
    add(DS, code, f"{'brick' if H == '1' else 'plate'}_{grid(L, W)}", status="check",
        note="meaning of the code read from sample images, not from a legend")
add(DS, "4-1-1-arch", "arch_1x4", status="check", note="arch brick")
add(DS, "1-1-circle", "round_brick", status="check", note="round piece; size not certain, so no grid")
add(DS, "2-0-circle", "round_plate", status="check", note="round flat piece; size not certain, so no grid")

# 5. Lego detection v4i: letter + 3 digits. Only the ones whose pictures are clear are kept.
DS = "Lego detection.v4i.coco"
for code, target, note in [
    ("C321", "brick_2x3", ""), ("C410", "plate_1x4", ""), ("C411", "brick_1x4", ""),
    ("C420", "plate_2x4", ""), ("C421", "brick_2x4", ""),
    ("P121", "slope_1x2", "slope"), ("P221", "slope_2x2", "slope"), ("P421", "slope_2x4", "slope"),
]:
    add(DS, code, target, status="check", note=note or "code read from sample images, not from a legend")
for code, why in [("C221", "pictures show round / odd pieces, unclear"), ("H221", "special part"), ("S111", "special part"),
                  ("S220", "round plate, size unclear"), ("W212", "window frame"), ("X121", "inverted slope?"),
                  ("X221", "inverted slope?"), ("Z111", "3 boxes only"),
                  ("C111", "only in valid/test, no train examples"), ("C210", "only in valid/test, no train examples"),
                  ("C211", "only in valid/test, no train examples"), ("C220", "only in valid/test, no train examples"),
                  ("C311", "only in valid/test, no train examples"), ("C320", "only in valid/test, no train examples"),
                  ("S110", "only in valid/test, no train examples")]:
    add(DS, code, "", status="unclear", note=why)

with open(HERE / "class_mapping_shape.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "source_class", "action", "target_class", "colour", "status", "note"])
    w.writerows(rows)
print(len(rows), "rows,", len({r[3] for r in rows if r[3]}), "target classes")
