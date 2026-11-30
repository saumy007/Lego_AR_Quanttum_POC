# Trains YOLO26n on ml/dataset. Usage:
#   python train.py smoke   -> 1 epoch on 5% of the data (checks the setup)
#   python train.py full    -> the real baseline run
import sys
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"

# Start from a model already trained on COCO (everyday objects), then teach it LEGO.
model = YOLO("yolo26n.pt")

settings = dict(
    data=str(HERE / "dataset" / "data.yaml"),  # image folders + the 24 class names
    imgsz=640,       # every image is resized to 640 px
    batch=16,        # images per step; limited by GPU memory (about 5.9 GB free)
    device=0,        # first GPU
    workers=4,       # CPU threads that load and augment images
    project=str(HERE / "runs"),
    hsv_h=0.0,       # no random hue shift: colour is part of the class label
)

if mode == "smoke":
    model.train(epochs=1, fraction=0.05, name="smoke", exist_ok=True, **settings)
else:
    model.train(epochs=50, patience=15, name="real_baseline", **settings)
    # Score on the test split after training.
    model.val(data=settings["data"], split="test", imgsz=640)
