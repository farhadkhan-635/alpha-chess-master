
from datasets import load_dataset

dataset = load_dataset(
    "neuralcrystal/chess-positions",
    "teacher",
    split="train",
    streaming=True
)

found = 0
scanned = 0
MAX_SCAN = 100000
MAX_EXAMPLES = 5

for sample in dataset:
    scanned += 1

    extreme_candidates = [
        candidate
        for candidate in sample["cands"]
        if abs(float(candidate["cp"])) >= 9000
    ]

    if not extreme_candidates:
        if scanned >= MAX_SCAN:
            break
        continue

    print("\n" + "=" * 60)
    print("POSITION:", scanned)
    print("FEN:", sample["fen"])
    print("Side to move:", sample["fen"].split()[1])
    print("Teacher move:", sample["move"])
    print("Main evaluation:", sample["cp"])

    teacher_candidate = next(
        (
            c for c in sample["cands"]
            if c["move"] == sample["move"]
        ),
        None
    )

    print("Teacher candidate evaluation:", teacher_candidate)

    print("\nExtreme candidate evaluations:")
    for candidate in extreme_candidates:
        print(candidate)

    print("\nBest 5 candidates by recorded cp:")
    for candidate in sorted(
        sample["cands"],
        key=lambda c: float(c["cp"]),
        reverse=True
    )[:5]:
        print(candidate)

    found += 1

    if found >= MAX_EXAMPLES or scanned >= MAX_SCAN:
        break

print("\nInvestigation complete.")
print("Positions scanned:", scanned)
print("Extreme examples found:", found)
