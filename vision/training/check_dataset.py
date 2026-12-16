from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("ALPHA_MINI_DATASET_DIR", REPO_ROOT / "alpha_mini_dataset"))
EXPECTED = {
    "b_bishop", "b_king", "b_knight", "b_pawn",
    "b_queen", "b_rook", "empty",
    "w_bishop", "w_king", "w_knight", "w_pawn",
    "w_queen", "w_rook"
}

all_hashes = {}
total = 0
corrupt = []
wrong_size = []
duplicates = []

for split in ("train", "val"):
    folder = ROOT / split
    print(f"\n{'=' * 45}\n{split.upper()}\n{'=' * 45}")

    if not folder.exists():
        print("MISSING FOLDER")
        continue

    counts = Counter()

    for class_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = [p for p in class_dir.iterdir() if p.is_file()]
        counts[class_dir.name] = len(files)

        for path in files:
            total += 1
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    if img.size != (120, 120):
                        wrong_size.append((str(path), img.size))

                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in all_hashes:
                    duplicates.append((str(path), all_hashes[digest]))
                else:
                    all_hashes[digest] = str(path)

            except Exception as e:
                corrupt.append((str(path), str(e)))

    for name in sorted(EXPECTED | set(counts)):
        print(f"{name:12} {counts.get(name, 0):5}")

    print("Split total:", sum(counts.values()))

print(f"\n{'=' * 45}\nOVERALL REPORT\n{'=' * 45}")
print("Total images:", total)
print("Corrupt images:", len(corrupt))
print("Wrong dimensions:", len(wrong_size))
print("Exact duplicate images:", len(duplicates))
print("Missing classes:", sorted(EXPECTED - {
    p.name
    for split in ("train", "val")
    for p in (ROOT / split).iterdir()
    if p.is_dir()
}) if ROOT.exists() else sorted(EXPECTED))

if corrupt:
    print("\nCORRUPT FILES:")
    for item in corrupt[:15]:
        print(item)

if wrong_size:
    print("\nWRONG DIMENSIONS:")
    for item in wrong_size[:15]:
        print(item)

if duplicates:
    print("\nDUPLICATES:")
    for item in duplicates[:15]:
        print(item)
