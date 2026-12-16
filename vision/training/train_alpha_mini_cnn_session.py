import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score

SEED = 42
VISION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VISION_DIR.parent
DATA_DIR = Path(os.environ.get("ALPHA_MINI_SESSION_DATASET_DIR", REPO_ROOT / "alpha_mini_dataset_session_split"))
MODEL_DIR = VISION_DIR / "models"
MODEL_PATH = MODEL_DIR / "chess_cnn_alpha_mini_session_best.pth"
META_PATH = MODEL_DIR / "chess_cnn_alpha_mini_session_meta.json"

if MODEL_PATH.exists() and os.environ.get("ALLOW_ALPHA_MINI_RETRAIN") != "1":
    raise SystemExit(
        "The existing Alpha Mini checkpoint is protected. "
        "Set ALLOW_ALPHA_MINI_RETRAIN=1 only when you intentionally want to replace it."
    )

EPOCHS = 12
BATCH_SIZE = 16
IMAGE_SIZE = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)

if not (DATA_DIR / "train").is_dir() or not (DATA_DIR / "val").is_dir():
    raise SystemExit("ERROR: session-split dataset train or val is missing.")

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

val_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=val_tf)

if train_ds.class_to_idx != val_ds.class_to_idx:
    raise SystemExit("ERROR: Train and validation class mappings differ.")

classes = train_ds.classes
print("Classes:", classes)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

MODEL_DIR.mkdir(exist_ok=True)

# Balanced sampling prevents the empty class from dominating training.
class_counts = np.bincount(train_ds.targets, minlength=len(classes))
if np.any(class_counts == 0):
    raise SystemExit("ERROR: At least one class has no training images.")

sample_weights = [1.0 / class_counts[label] for label in train_ds.targets]
sampler = WeightedRandomSampler(
    sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

try:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    print("Using pretrained ResNet-18 weights.")
except Exception as exc:
    print("Pretrained weights unavailable; using random initialization.")
    print("Reason:", str(exc)[:250])
    model = models.resnet18(weights=None)

model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0001, weight_decay=0.0001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

best_macro_f1 = -1.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(predictions)
            all_labels.extend(labels.tolist())

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        labels=list(range(len(classes))),
        average="macro",
        zero_division=0
    )

    avg_loss = running_loss / len(train_ds)
    scheduler.step(macro_f1)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | "
        f"Validation macro-F1: {macro_f1:.4f}"
    )

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1

        # Save a plain state_dict for easy ResNet-18 loading later.
        torch.save(model.state_dict(), MODEL_PATH)

        metadata = {
            "architecture": "resnet18",
            "dataset": "alpha_mini_dataset_session_split",
            "image_size": IMAGE_SIZE,
            "classes": classes,
            "class_to_idx": train_ds.class_to_idx,
            "best_validation_macro_f1": best_macro_f1,
            "epoch": epoch
        }
        META_PATH.write_text(json.dumps(metadata, indent=2))
        print("Saved new best Alpha Mini model.")

print("\nTraining finished.")
print("Best validation macro-F1:", round(best_macro_f1, 4))
print("Model:", MODEL_PATH)
print("Metadata:", META_PATH)
print("Original chess_cnn_best.pth was not changed.")
