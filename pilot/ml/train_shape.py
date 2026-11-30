# Trains YOLO26n on ml/dataset_shape (shape + grid classes, no colour). Usage:
#   python train_shape.py smoke   -> 1 epoch on 5% of the data (checks the setup, about 1-2 minutes)
#   python train_shape.py full    -> the real run (50 epochs, stops early if it stops improving)
# Results go to ml/runs/shape_<mode>/ (results.csv, confusion_matrix.png, weights/best.pt).
import sys
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"

model = YOLO("yolo26n.pt")  # start from COCO weights, then teach it LEGO shapes

settings = dict(
    data=str(HERE / "dataset_shape" / "data.yaml"),  # 57 shape + grid classes
    imgsz=640,
    batch=16,
    device=0,
    workers=4,
    project=str(HERE / "runs"),
    # Colour is no longer part of the class, so colour augmentation is now allowed. It also makes the
    # detector less dependent on the blue cast / greyscale of single datasets.
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    flipud=0.5,      # pieces lie on a table: top-down views can be any way up
    degrees=0.0,
)

if mode == "smoke":
    model.train(epochs=1, fraction=0.05, name="shape_smoke", exist_ok=True, **settings)
else:
    model.train(epochs=50, patience=15, name="shape_full", exist_ok=True, **settings)
    model.val(data=settings["data"], split="test", imgsz=640)  # final score on the untouched test split
