"""
Final evaluation of a trained ranking model on the untouched holdout and
official test splits of data/processed_v3 (candidate-set evaluation, NOT playing).

Run each split ONCE per finished model. Do not tune anything on these numbers.

    python -m src.evaluation.evaluate_v3
    python -m src.evaluation.evaluate_v3 --checkpoint models/rank_v3_full_best.pth --name rank_v3_full
"""
import argparse
import json
import time
from pathlib import Path

import torch

from src.networks.move_model import ChessMoveNet
from src.training.ranking import Split, evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/rank_v3_full_best.pth")
    p.add_argument("--data", default="data/processed_v3")
    p.add_argument("--name", default="rank_v3_full")
    return p.parse_args()


def show(tag, m, seconds, n):
    print(f"\n{tag}  ({n} positions, {n / seconds:.0f} positions/s)")
    print(f"  random baseline: good {m['rnd_good']:.2%} | blunder {m['rnd_blunder']:.2%} | "
          f"regret {m['rnd_regret']:.3f} | top1 {m['rnd_top1']:.2%} | "
          f"top3 {m['rnd_top3']:.2%} | top5 {m['rnd_top5']:.2%}")
    print(f"  model:           good {m['good']:.2%} | blunder {m['blunder']:.2%} | "
          f"regret {m['regret']:.3f} | top1 {m['top1']:.2%} | "
          f"top3 {m['top3']:.2%} | top5 {m['top5']:.2%}")
    print(f"  pairwise accuracy {m['pair_acc']:.2%} (non-mate {m['pair_acc_nonmate']:.2%}) | "
          f"alt hit {m['alt_hit']:.2%}")


def main():
    args = parse_args()
    result_path = Path("results") / f"eval_{args.name}.json"
    if result_path.exists():
        raise SystemExit(f"{result_path} already exists. This test is run once per model. "
                         "Use another --name only for a different finished model.")
    Path("results").mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ChessMoveNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded {args.checkpoint} (epoch {checkpoint['epoch']}, "
          f"validation regret {checkpoint['validation']['regret']:.4f})")

    results = {"checkpoint": args.checkpoint, "epoch": checkpoint["epoch"],
               "data": args.data, "built": time.strftime("%Y-%m-%d %H:%M")}
    for split_name in ("holdout", "official_test"):
        split = Split(Path(args.data) / f"{split_name}.npz")
        start = time.time()
        metrics = evaluate(model, split, device)
        seconds = time.time() - start
        show(split_name.upper(), metrics, seconds, len(split))
        results[split_name] = dict(metrics, positions=len(split))

    result_path.write_text(json.dumps(results, indent=2))
    print("\nSaved", result_path)
    print("Reminder: this is candidate-set evaluation, not playing strength.")


if __name__ == "__main__":
    main()