"""
Read-only audit of the RAW dataset rows (Stage B/C).

Run from the project root:
    python -m src.data.audit_raw_scores 20000
    python -m src.data.audit_raw_scores 2000 test

It answers: are candidates legal, what do the +-99xx scores mean,
which side are scores measured from, and how trustworthy are `alts`.
It writes nothing.
"""
import sys
from collections import Counter

import chess


def mate_in_one_exists(board):
    for move in board.legal_moves:
        board.push(move)
        mated = board.is_checkmate()
        board.pop()
        if mated:
            return True
    return False


def pct(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "n/a"


def quantiles(values):
    if not values:
        return "no data"
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return " | ".join(f"p{int(q*100)}={pick(q):.0f}" for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99))


def audit(rows, limit):
    c = Counter()
    sources = Counter()
    # exact extreme value -> [count, count where the mate-in-1 check agreed]
    losing_vals = {}
    winning_vals = {}
    alt_gap, teacher_gap, depth_gap = [], [], []
    perspective = Counter()

    for n, row in enumerate(rows):
        if n >= limit:
            break
        c["rows"] += 1
        sources[str(row.get("source"))] += 1
        if row.get("group") is None:
            c["group_missing"] += 1

        try:
            board = chess.Board(row["fen"])
            if not board.is_valid():
                c["invalid_fen"] += 1
                continue
        except ValueError:
            c["invalid_fen"] += 1
            continue

        legal = {m.uci(): m for m in board.legal_moves}
        cands = row["cands"] or []
        cand_cp = {}
        seen = set()
        for item in cands:
            uci, cp = item["move"], item["cp"]
            if uci in seen:
                c["duplicate_candidates"] += 1
            seen.add(uci)
            cand_cp[uci] = float(cp)
        c["candidates_total"] += len(cands)
        c["legal_total"] += len(legal)

        # --- legality of the raw candidates ---
        for uci in seen:
            if uci not in legal:
                c["illegal_candidates"] += 1
        c["legal_moves_without_score"] += sum(1 for u in legal if u not in cand_cp)
        if not any(u in legal for u in cand_cp):
            c["rows_no_legal_candidate"] += 1

        teacher = row["move"]
        if teacher not in legal:
            c["teacher_illegal"] += 1
        if teacher not in cand_cp:
            c["teacher_not_in_cands"] += 1

        # --- score tiers and what they mean ---
        for uci, cp in cand_cp.items():
            if uci not in legal:
                continue
            if abs(cp) >= 9000:
                c["extreme_legal_candidates"] += 1
                board.push(legal[uci])
                if cp <= -9000:
                    agree = mate_in_one_exists(board)
                    losing_vals.setdefault(int(cp), [0, 0])
                    losing_vals[int(cp)][0] += 1
                    losing_vals[int(cp)][1] += int(agree)
                else:
                    agree = board.is_checkmate()
                    winning_vals.setdefault(int(cp), [0, 0])
                    winning_vals[int(cp)][0] += 1
                    winning_vals[int(cp)][1] += int(agree)
                board.pop()

        # --- perspective test: does a mating move score + for the mover? ---
        for uci, move in legal.items():
            board.push(move)
            mates = board.is_checkmate()
            board.pop()
            if mates and uci in cand_cp:
                side = "white_to_move" if board.turn else "black_to_move"
                perspective[(side, "positive" if cand_cp[uci] > 0 else "negative")] += 1

        # --- alts and score noise (ignore mate-tier rows for the cp gaps) ---
        best = max(cand_cp.values()) if cand_cp else None
        alts = row.get("alts") or []
        for a in alts:
            if a not in cand_cp:
                c["alts_not_in_cands"] += 1
            elif cand_cp[a] <= -9000:
                c["alts_with_mated_score"] += 1
            elif best is not None and best < 9000 and best - cand_cp[a] > 100:
                c["alts_more_than_100cp_below_best_cand"] += 1
            c["alts_total"] += 1
        if teacher in cand_cp and best is not None and abs(best) < 9000 and abs(cand_cp[teacher]) < 9000:
            teacher_gap.append(best - cand_cp[teacher])
            depth_gap.append(row["cp"] - cand_cp[teacher])

    r = c["rows"]
    print("\n========== RAW DATASET AUDIT ==========")
    print("Rows audited:", r, "| sources:", dict(sources))
    print("Rows with group missing:", c["group_missing"], pct(c["group_missing"], r))
    print("Invalid FENs:", c["invalid_fen"])
    print("Teacher move illegal:", c["teacher_illegal"], "| not in candidates:", c["teacher_not_in_cands"])
    print("Rows with no legal candidate:", c["rows_no_legal_candidate"])
    print("\nCandidates total:", c["candidates_total"], "| avg per row:", round(c["candidates_total"] / max(r, 1), 2))
    print("Legal moves avg per row:", round(c["legal_total"] / max(r, 1), 2))
    print("ILLEGAL candidates:", c["illegal_candidates"], pct(c["illegal_candidates"], c["candidates_total"]))
    print("Duplicate candidates:", c["duplicate_candidates"])
    print("Legal moves with no score:", c["legal_moves_without_score"], pct(c["legal_moves_without_score"], c["legal_total"]))
    print("\nExtreme (|cp|>=9000) LEGAL candidates:", c["extreme_legal_candidates"])
    print("Losing values  (cp: count, share where opponent has mate-in-1 after the move):")
    for v in sorted(losing_vals):
        n, ok = losing_vals[v]
        print(f"   {v}: {n}  mate-in-1 reply {pct(ok, n)}")
    print("Winning values (cp: count, share where the move itself checkmates):")
    for v in sorted(winning_vals):
        n, ok = winning_vals[v]
        print(f"   {v}: {n}  immediate mate {pct(ok, n)}")
    print("\nPerspective test (mating move's score sign, by side to move):")
    for k in sorted(perspective):
        print("  ", k, perspective[k])
    print("\nalts total:", c["alts_total"],
          "| not in cands:", c["alts_not_in_cands"],
          "| with mated score:", c["alts_with_mated_score"],
          "| >100cp below best cand:", c["alts_more_than_100cp_below_best_cand"])
    print("\nTeacher candidate score vs best candidate score (cp, non-mate rows):")
    print("  ", quantiles(teacher_gap))
    print("Main cp minus teacher candidate score (depth 10 vs depth 8):")
    print("  ", quantiles(depth_gap))


def main():
    from datasets import load_dataset
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    split = sys.argv[2] if len(sys.argv) > 2 else "train"
    ds = load_dataset("neuralcrystal/chess-positions", "teacher", split=split, streaming=True)
    audit(ds, limit)


if __name__ == "__main__":
    main()