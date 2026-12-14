"""
Shared pieces for the ranking model: score conversion, data, loss, metrics.

SCORE CONVERSION (one rule, used by training AND evaluation)
  Raw dataset scores are centipawns from the side to move's point of view.
  Scores of 9000 or more in size are mates: 10000 - |score| = moves to mate.

  normal move : value = 0.9 * tanh(cp / 600)        -> between -0.9 and +0.9
  winning mate: value = +(1.0 - 0.005 * (N - 1))    -> about +1.0 down to +0.96
  losing mate : value = -(1.0 - 0.005 * (N - 1))    -> about -1.0 up to -0.96

  So any mate beats any normal move, a faster win beats a slower win,
  and a slower loss beats a faster loss. Nothing is clipped away.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MATE_LIMIT = 9000.0
MARGIN = 0.08        # ignore move pairs whose values differ by less (about 55 cp near 0)
PAIR_SCALE = 5.0
GOOD_TOL = 0.05      # chosen move counts as "good" if within this of the best move
BLUNDER_TOL = 0.30   # chosen move counts as a blunder if worse than best by more than this


def scores_to_values(cp):
    magnitude = cp.abs()
    is_mate = magnitude >= MATE_LIMIT
    moves_to_mate = (10000.0 - magnitude).clamp(min=1.0)
    mate_value = (1.0 - 0.005 * (moves_to_mate - 1.0)).clamp(min=0.91)
    normal_value = 0.9 * torch.tanh(cp / 600.0)
    return torch.where(is_mate, torch.sign(cp) * mate_value, normal_value)


class Split:
    """One split held in memory. Reads a single file (train.npz) or shard
    files (train_000.npz, train_001.npz, ...). Boards and moves may be stored
    as float16; each batch is converted back to float32."""

    def __init__(self, path):
        path = Path(path)
        files = [path] if path.exists() else sorted(
            path.parent.glob(f"{path.stem}_[0-9][0-9][0-9].npz"))
        if not files:
            raise FileNotFoundError(f"No data found for {path}")

        # pass 1: count sizes only
        n_pos = n_mov = 0
        for f in files:
            with np.load(f) as d:
                n_pos += len(d["targets"])
                n_mov += int(d["offsets"][-1])

        # pass 2: fill pre-allocated arrays one shard at a time (low memory)
        self.boards = None
        self.offsets = np.zeros(n_pos + 1, dtype=np.int64)
        pos = mov = 0
        for f in files:
            with np.load(f) as d:
                b, m = d["boards"], d["moves"]
                if self.boards is None:
                    self.boards = np.empty((n_pos,) + b.shape[1:], dtype=b.dtype)
                    self.moves = np.empty((n_mov,) + m.shape[1:], dtype=m.dtype)
                    self.targets = np.empty(n_pos, dtype=np.int64)
                    self.scores = np.empty(n_mov, dtype=np.float32)
                    self.alts = np.empty(n_mov, dtype=np.bool_)
                o = d["offsets"]
                n, k = len(b), len(m)
                self.boards[pos:pos + n] = b
                self.moves[mov:mov + k] = m
                self.targets[pos:pos + n] = d["targets"]
                self.scores[mov:mov + k] = d["candidate_scores"]
                self.alts[mov:mov + k] = d["alternative_masks"]
                self.offsets[pos + 1:pos + n + 1] = o[1:] + mov
                pos += n
                mov += k
        print(f"loaded {path.stem}: {n_pos} positions from {len(files)} file(s)", flush=True)

    def __len__(self):
        return len(self.boards)

    def batch(self, idx):
        idx = np.asarray(idx)
        starts = self.offsets[idx]
        counts = self.offsets[idx + 1] - starts
        width = int(counts.max())
        n = len(idx)
        moves = np.zeros((n, width, 135), dtype=np.float32)
        scores = np.zeros((n, width), dtype=np.float32)
        alts = np.zeros((n, width), dtype=np.bool_)
        mask = np.zeros((n, width), dtype=np.bool_)
        for b in range(n):
            s, c = int(starts[b]), int(counts[b])
            moves[b, :c] = self.moves[s:s + c]
            scores[b, :c] = self.scores[s:s + c]
            alts[b, :c] = self.alts[s:s + c]
            mask[b, :c] = True
        return (
            torch.from_numpy(self.boards[idx]).float(),
            torch.from_numpy(moves),
            torch.from_numpy(mask),
            torch.from_numpy(scores),
            torch.from_numpy(alts),
            torch.from_numpy(self.targets[idx]),
        )


def ranking_loss(preds, scores, mask):
    """Regression on values + pairwise ranking, each averaged per position."""
    values = scores_to_values(scores)
    maskf = mask.float()
    count = maskf.sum(1).clamp(min=1.0)
    p = preds.masked_fill(~mask, 0.0)

    reg_per_position = (
        F.smooth_l1_loss(p, values, reduction="none") * maskf
    ).sum(1) / count
    regression = reg_per_position.mean()

    diff = values.unsqueeze(2) - values.unsqueeze(1)
    valid = (mask.unsqueeze(2) & mask.unsqueeze(1) & (diff >= MARGIN)).float()
    pred_diff = p.unsqueeze(2) - p.unsqueeze(1)
    pair_loss = F.softplus(-pred_diff * PAIR_SCALE) * valid
    pair_count = valid.sum(dim=(1, 2))
    has_pairs = pair_count > 0
    if has_pairs.any():
        per_position = pair_loss.sum(dim=(1, 2)) / pair_count.clamp(min=1.0)
        pairwise = per_position[has_pairs].mean()
    else:
        pairwise = regression * 0.0

    return regression + pairwise, regression, pairwise


@torch.no_grad()
def batch_metrics(preds, scores, mask, targets, alts):
    """Returns SUMS over the positions in the batch (divide by positions later)."""
    values = scores_to_values(scores)
    count = mask.float().sum(1)
    p = preds.masked_fill(~mask, 0.0)

    best = values.masked_fill(~mask, -10.0).max(1).values
    chosen = preds.argmax(1)
    chosen_value = values.gather(1, chosen.unsqueeze(1)).squeeze(1)
    regret = best - chosen_value

    k = min(5, preds.size(1))
    top = preds.topk(k, dim=1).indices
    hit1 = (chosen == targets).float()
    hit3 = (top[:, :3] == targets.unsqueeze(1)).any(1).float()
    hit5 = (top[:, :5] == targets.unsqueeze(1)).any(1).float()
    alt_hit = alts.gather(1, chosen.unsqueeze(1)).squeeze(1).float()

    all_regret = best.unsqueeze(1) - values
    rnd_good = (((all_regret <= GOOD_TOL) & mask).float().sum(1)) / count
    rnd_blunder = (((all_regret > BLUNDER_TOL) & mask).float().sum(1)) / count
    rnd_regret = (all_regret * mask.float()).sum(1) / count

    diff = values.unsqueeze(2) - values.unsqueeze(1)
    valid = mask.unsqueeze(2) & mask.unsqueeze(1) & (diff >= MARGIN)
    correct = (p.unsqueeze(2) - p.unsqueeze(1) > 0) & valid
    normal = scores.abs() < MATE_LIMIT
    valid_nm = valid & normal.unsqueeze(2) & normal.unsqueeze(1)
    correct_nm = correct & valid_nm

    return {
        "positions": float(len(preds)),
        "top1": hit1.sum().item(), "top3": hit3.sum().item(), "top5": hit5.sum().item(),
        "good": (regret <= GOOD_TOL).float().sum().item(),
        "blunder": (regret > BLUNDER_TOL).float().sum().item(),
        "regret": regret.sum().item(),
        "alt_hit": alt_hit.sum().item(),
        "pairs": valid.sum().item(), "pairs_correct": correct.sum().item(),
        "pairs_nm": valid_nm.sum().item(), "pairs_nm_correct": correct_nm.sum().item(),
        "rnd_top1": (1.0 / count).sum().item(),
        "rnd_top3": (count.clamp(max=3) / count).sum().item(),
        "rnd_top5": (count.clamp(max=5) / count).sum().item(),
        "rnd_good": rnd_good.sum().item(),
        "rnd_blunder": rnd_blunder.sum().item(),
        "rnd_regret": rnd_regret.sum().item(),
    }


def finish(sums):
    n = max(sums["positions"], 1.0)
    out = {k: sums[k] / n for k in
           ["top1", "top3", "top5", "good", "blunder", "regret", "alt_hit",
            "rnd_top1", "rnd_top3", "rnd_top5", "rnd_good", "rnd_blunder", "rnd_regret"]}
    out["pair_acc"] = sums["pairs_correct"] / max(sums["pairs"], 1.0)
    out["pair_acc_nonmate"] = sums["pairs_nm_correct"] / max(sums["pairs_nm"], 1.0)
    for k in ("loss", "regression", "pairwise"):
        if k in sums:
            out[k] = sums[k] / n
    return out


def add_sums(total, new):
    for k, v in new.items():
        total[k] = total.get(k, 0.0) + v


@torch.no_grad()
def evaluate(model, split, device, indices=None, batch_size=128):
    model.eval()
    if indices is None:
        indices = np.arange(len(split))
    total = {}
    for i in range(0, len(indices), batch_size):
        boards, moves, mask, scores, alts, targets = [
            t.to(device) for t in split.batch(indices[i:i + batch_size])
        ]
        preds = model(boards, moves, mask)
        loss, reg, pair = ranking_loss(preds, scores, mask)
        sums = batch_metrics(preds, scores, mask, targets, alts)
        n = len(boards)
        sums.update(loss=loss.item() * n, regression=reg.item() * n, pairwise=pair.item() * n)
        add_sums(total, sums)
    return finish(total)