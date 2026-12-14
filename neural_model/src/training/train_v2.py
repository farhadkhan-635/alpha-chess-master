"""
Training for the ranking model (new pipeline).

Sanity test first (can the model memorise 256 positions?):
    python -m src.training.train_v2 --mode overfit

Real run (saves NEW checkpoints, never overwrites old ones):
    python -m src.training.train_v2 --mode train --name rank_v2 --epochs 20
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.networks.move_model import ChessMoveNet
from src.training.ranking import (
    Split, add_sums, batch_metrics, evaluate, finish, ranking_loss,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["overfit", "train"], required=True)
    p.add_argument("--data", default="data/processed_v2")
    p.add_argument("--name", default="rank_v2")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample", type=int, default=256)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, split, indices, optimizer, device, batch_size, rng):
    model.train()
    order = rng.permutation(indices)
    total = {}
    start = time.time()
    for i in range(0, len(order), batch_size):
        boards, moves, mask, scores, alts, targets = [
            t.to(device) for t in split.batch(order[i:i + batch_size])
        ]
        preds = model(boards, moves, mask)
        loss, reg, pair = ranking_loss(preds, scores, mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sums = batch_metrics(preds.detach(), scores, mask, targets, alts)
        n = len(boards)
        sums.update(loss=loss.item() * n, regression=reg.item() * n, pairwise=pair.item() * n)
        add_sums(total, sums)
    seconds = time.time() - start
    result = finish(total)
    result["pos_per_sec"] = len(order) / max(seconds, 1e-9)
    return result


def show_baseline(m):
    print("Random-move baseline on this data: "
          f"top1 {m['rnd_top1']:.2%} | top3 {m['rnd_top3']:.2%} | top5 {m['rnd_top5']:.2%} | "
          f"good move {m['rnd_good']:.2%} | blunder {m['rnd_blunder']:.2%} | regret {m['rnd_regret']:.3f}")


def line(tag, m):
    return (f"{tag}: loss {m['loss']:.4f} (reg {m['regression']:.4f}, pair {m['pairwise']:.4f}) | "
            f"pair acc {m['pair_acc']:.2%} (non-mate {m['pair_acc_nonmate']:.2%}) | "
            f"top1 {m['top1']:.2%} top3 {m['top3']:.2%} top5 {m['top5']:.2%} | "
            f"good {m['good']:.2%} blunder {m['blunder']:.2%} regret {m['regret']:.3f}")


def overfit(args, device):
    epochs = args.epochs or 300
    lr = args.lr or 1e-3
    batch = args.batch or 16
    data = Split(Path(args.data) / "train.npz")
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(data), size=min(args.sample, len(data)), replace=False)
    model = ChessMoveNet().to(device)
    # A memorisation test must switch off regularisation, otherwise it tests the wrong thing.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    print(f"OVERFIT TEST: {len(indices)} positions, {epochs} epochs, lr {lr}, batch {batch}")
    show_baseline(evaluate(model, data, device, indices))
    last = None
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, data, indices, optimizer, device, batch, rng)
        if epoch in (1, 10) or epoch % 25 == 0 or epoch == epochs:
            last = evaluate(model, data, device, indices)
            print(f"Epoch {epoch:3d} | " + line("fit", last))
    ok = last["pair_acc"] >= 0.95
    print("\nRESULT:", "PASS - the model can memorise a small set."
          if ok else "FAIL - the model could not memorise 256 positions. Do not train yet.")


def train(args, device):
    epochs = args.epochs or 20
    lr = args.lr or 1e-3
    batch = args.batch or 64
    out_models = Path("models")
    best_path = out_models / f"{args.name}_best.pth"
    last_path = out_models / f"{args.name}_last.pth"
    if best_path.exists() or last_path.exists():
        raise SystemExit(f"{best_path} or {last_path} already exists. Pick a new --name.")
    Path("logs").mkdir(exist_ok=True)
    out_models.mkdir(exist_ok=True)
    log_path = Path("logs") / f"{args.name}_log.csv"

    train_data = Split(Path(args.data) / "train.npz")
    val_data = Split(Path(args.data) / "validation.npz")
    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(train_data))

    model = ChessMoveNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    print(f"TRAIN: {len(train_data)} train / {len(val_data)} validation positions")
    print(f"epochs {epochs} | batch {batch} | lr {lr} | seed {args.seed} | device {device}")
    show_baseline(evaluate(model, val_data, device))

    config = dict(vars(args), epochs=epochs, lr=lr, batch=batch)
    best_regret = float("inf")
    rows = []
    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(model, train_data, indices, optimizer, device, batch, rng)
        va = evaluate(model, val_data, device)
        scheduler.step()
        print(f"\nEpoch {epoch}/{epochs} | {tr['pos_per_sec']:.0f} positions/s | lr {optimizer.param_groups[0]['lr']:.6f}")
        print(line("  train", tr))
        print(line("  valid", va))
        rows.append({"epoch": epoch, "pos_per_sec": round(tr["pos_per_sec"]),
                     **{f"train_{k}": v for k, v in tr.items() if k != "pos_per_sec"},
                     **{f"val_{k}": v for k, v in va.items()}})
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(),
                      "config": config, "validation": va}
        torch.save(checkpoint, last_path)
        if va["regret"] < best_regret:
            best_regret = va["regret"]
            torch.save(checkpoint, best_path)
            print(f"  best so far (validation regret {best_regret:.4f}) -> saved {best_path}")
    print("\nTraining complete. Best validation regret:", round(best_regret, 4))


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    if args.mode == "overfit":
        overfit(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()