"""Validate Alpha Mini model files and dataset mapping without connecting to hardware."""
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets, models, transforms

import os

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "vision" / "models" / "chess_cnn_alpha_mini_best.pth"
META = ROOT / "vision" / "models" / "chess_cnn_alpha_mini_meta.json"
DATASET_ROOT = Path(os.environ.get("ALPHA_MINI_DATASET_DIR", ROOT / "alpha_mini_dataset"))
TRAIN = DATASET_ROOT / "train"
VAL = DATASET_ROOT / "val"

def main():
    for path in (MODEL, META, TRAIN, VAL):
        if not path.exists():
            raise SystemExit(f"MISSING: {path}")

    metadata = json.loads(META.read_text(encoding="utf-8"))
    if metadata.get("dataset") != "alpha_mini_dataset":
        raise SystemExit("ERROR: metadata does not identify alpha_mini_dataset.")
    classes = metadata.get("classes", [])
    mapping = metadata.get("class_to_idx", {})
    if len(classes) != 13 or len(mapping) != 13:
        raise SystemExit("ERROR: expected 13 classes in Alpha Mini metadata.")

    train_ds = datasets.ImageFolder(TRAIN)
    val_ds = datasets.ImageFolder(VAL)
    if train_ds.class_to_idx != mapping or val_ds.class_to_idx != mapping:
        raise SystemExit("ERROR: dataset class order does not match Alpha Mini metadata.")

    image_size = int(metadata.get("image_size", 128))
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    sample_path, sample_label = val_ds.samples[0]
    with Image.open(sample_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    predicted = int(probabilities.argmax())

    print("ALPHA MINI SETUP: PASS")
    print(f"Checkpoint: {MODEL.relative_to(ROOT)}")
    print(f"Metadata: {META.relative_to(ROOT)}")
    print(f"Classes: {len(classes)}")
    print(f"Train images: {len(train_ds)}")
    print(f"Validation images: {len(val_ds)}")
    print(f"Sample inference: expected={classes[sample_label]}, predicted={classes[predicted]}, confidence={float(probabilities[predicted]):.3f}")
    print("This test does not connect to the robot or camera.")

if __name__ == "__main__":
    main()
