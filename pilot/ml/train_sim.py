# Training on the simulated data.   Usage (from pilot/ml, with the .venv):
#   python train_sim.py sim  [set]     -> train ONLY on simulated pictures (measures the sim-to-real gap)
#   python train_sim.py finetune [set] -> start from the sim model, then continue on your REAL dataset
#   python train_sim.py smoke  [set]   -> 1 epoch on 5% of the data (checks the setup)
#   python train_sim.py shapes [set]   -> train the SHAPE-only detector (brick_1x3, plate_1x5 ...) on dataset_sim/[set]; keeps colour augmentation ON
# [set] = folder name in dataset_sim/ (default "full").
# The sim has its own class list (colour_kind_grid), your real set has 24 classes, so we do NOT mix the two in one run:
# fine-tuning keeps the learned "what is a brick" filters and builds a new output layer for the real classes.
import sys
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
sim_set = sys.argv[2] if len(sys.argv) > 2 else "full"
SIM_DATA = HERE / "dataset_sim" / sim_set / "data.yaml"
REAL_DATA = HERE / "dataset" / "data.yaml"

common = dict(imgsz=640, batch=16, device=0, workers=4, project=str(HERE / "runs"), hsv_h=0.0)  # hsv_h=0: colour is the class

if mode == "smoke":
    YOLO("yolo26n.pt").train(data=str(SIM_DATA), epochs=1, fraction=0.05, name="sim_smoke", exist_ok=True, **common)
elif mode == "sim":
    YOLO("yolo26n.pt").train(data=str(SIM_DATA), epochs=40, patience=10, name="sim_only", **common)
    # NOTE: the sim classes differ from the 24 real ones, so there is no automatic score on real pictures here.
    # Look at it instead: yolo predict model=runs/sim_only/weights/best.pt source=<your phone photos> save=True
elif mode == "finetune":
    start = HERE / "runs" / "sim_only" / "weights" / "best.pt"
    model = YOLO(str(start))
    model.train(data=str(REAL_DATA), epochs=40, patience=10, lr0=0.002, name="sim_then_real", **common)
    model.val(data=str(REAL_DATA), split="test", imgsz=640)
elif mode == "shapes":
    # Colour is not part of the label here, so the model should ignore it: leave the default colour augmentation on (no hsv_h=0).
    shape_common = {k: v for k, v in common.items() if k != "hsv_h"}
    YOLO("yolo26n.pt").train(data=str(SIM_DATA), epochs=60, patience=15, name=f"shapes_{sim_set}", **shape_common)
else:
    raise SystemExit("mode must be smoke, sim, finetune or shapes")
