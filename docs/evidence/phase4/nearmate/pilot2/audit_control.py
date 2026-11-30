#!/usr/bin/env python3
"""Independent audit of the matched strong-side-to-move random control.

Checks that every control FEN is:
  * standard KQ/KR vs K with exactly the expected material;
  * legal (kings not adjacent, side not to move not in check, non-terminal);
  * strong side to move;
  * NOT a forced mate within 7 plies under the independent Python minimax;
  * canonicalized correctly;
  * disjoint from the near-mate treatment and held-out FENs.

Usage:
  python3 audit_control.py <control-positions.jsonl> <positions.jsonl>
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import audit_mate as am  # noqa: E402
import audit_canonical as ac  # noqa: E402


def main(control_path, near_path):
    control = [json.loads(line) for line in open(control_path) if line.strip()]
    near = [json.loads(line) for line in open(near_path) if line.strip()]
    train = {p["fen"] for p in near if p["split"] == "train"}
    held = {p["fen"] for p in near if p["split"] == "held_out"}
    errors = []
    keys = set()
    per_family = {}
    for row in control:
        fen = row["fen"]
        board, side = am.parse_fen(fen)
        strong_pieces = [ch for ch in board.values() if ch.upper() in "QR"]
        if len(strong_pieces) != 1:
            errors.append((fen, "expected exactly one Q/R"))
            continue
        strong = strong_pieces[0]
        attacker = am.color_of(strong)
        if side != attacker:
            errors.append((fen, "strong side is not to move"))
        if row["side_to_move"] != attacker or row["strong_side"] != attacker:
            errors.append((fen, "recorded side fields disagree"))
        if am.in_check(board, am.other(side)):
            errors.append((fen, "side not to move is in check"))
        # Kings not adjacent.
        wk = am.king_square(board, "white")
        bk = am.king_square(board, "black")
        if max(abs(wk[0] - bk[0]), abs(wk[1] - bk[1])) <= 1:
            errors.append((fen, "kings adjacent"))
        # Non-terminal and not a forced mate within 7 plies.
        if not am.legal_moves(board, side):
            errors.append((fen, "terminal / no legal moves"))
        if am.minimal_mate(board, side, attacker, 7) is not None:
            errors.append((fen, "is a forced mate within 7 plies"))
        # Canonical key.
        if ac.canonical(fen) != row["canonical_key"]:
            errors.append((fen, "canonical key mismatch"))
        keys.add(row["canonical_key"])
        per_family[row["family"]] = per_family.get(row["family"], 0) + 1
    overlap_train = len({r["fen"] for r in control} & train)
    overlap_held = len({r["fen"] for r in control} & held)
    result = {
        "positions": len(control),
        "per_family": per_family,
        "unique_keys": len(keys),
        "overlap_treatment_train": overlap_train,
        "overlap_held_out": overlap_held,
        "errors": errors,
        "ok": not errors and len(keys) == len(control) and overlap_train == 0
        and overlap_held == 0,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
