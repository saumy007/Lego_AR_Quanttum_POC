
from ultralytics import YOLOE

# Load pretrained YOLOE segmentation model
model = YOLOE("yoloe-26s-seg.pt")

# Define objects you want to detect
vocabulary = [
    "cube",
    "box",
    "lego"
]

# Set custom vocabulary
model.set_classes(vocabulary)

# Image path (absolute path recommended)
image_path = "/home/saumy/KuantumCERN Project/pilot/lego_images/3.jpg"

# Run inference
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=True
)

# Print detection results
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            f"Detected: {vocabulary[class_id]} | "
            f"Confidence: {confidence:.2f}"
        )

print("Inference completed!")

