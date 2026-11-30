#!/usr/bin/env python3
"""Independent KQK/KRK forced-mate audit for the near-mate experiment.

This is deliberately separate from the Rust verifier: it re-implements the
small chess subset from the FEN in Python and checks that each recorded
minimal mate bound is exactly right (the claimed bound is a forced mate and
bound - 2 is not). It is an audit, not the generator, and it is not used to
label any training data.

Usage: python3 audit_mate.py runs/nearmate-v1/positions.jsonl
"""

import json
import sys
from functools import lru_cache

FILES = "abcdefgh"


def parse_fen(fen):
    placement, side_to_move, *_ = fen.split()
    rows = placement.split("/")
    assert len(rows) == 8, f"bad FEN: {fen}"
    board = {}
    for r, row in enumerate(rows):  # r = 0 is rank 8
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                board[(7 - r, f)] = ch  # rank index 0..7
                f += 1
        assert f == 8, f"bad FEN: {fen}"
    side = {"w": "white", "b": "black"}.get(side_to_move)
    assert side, f"bad side to move: {fen}"
    return board, side


def color_of(ch):
    return "white" if ch.isupper() else "black"


def other(side):
    return "black" if side == "white" else "white"


def king_square(board, side):
    target = "K" if side == "white" else "k"
    for sq, ch in board.items():
        if ch == target:
            return sq
    raise AssertionError(f"no king for {side}")


def is_attacked(board, sq, by_side):
    """Is `sq` attacked by any piece of `by_side` (king, queen or rook)?"""
    tr, tf = sq
    for (r, f), ch in board.items():
        if color_of(ch) != by_side:
            continue
        piece = ch.upper()
        dr, df = tr - r, tf - f
        if piece == "K":
            if max(abs(dr), abs(df)) == 1:
                return True
        elif piece == "Q":
            if (dr == 0 or df == 0 or abs(dr) == abs(df)) and path_clear(board, (r, f), sq):
                return True
        elif piece == "R":
            if (dr == 0 or df == 0) and path_clear(board, (r, f), sq):
                return True
    return False


def path_clear(board, start, target):
    sr, sf = start
    tr, tf = target
    dr = (tr > sr) - (tr < sr)
    df = (tf > sf) - (tf < sf)
    r, f = sr + dr, sf + df
    while (r, f) != (tr, tf):
        if (r, f) in board:
            return False
        r += dr
        f += df
    return True


def moves_for(board, side):
    """Pseudo-legal moves; the enemy king is not capturable."""
    out = []
    enemy = other(side)
    for sq, ch in board.items():
        if color_of(ch) != side:
            continue
        piece = ch.upper()
        r, f = sq
        if piece == "K":
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    if dr == 0 and df == 0:
                        continue
                    t = (r + dr, f + df)
                    if not (0 <= t[0] <= 7 and 0 <= t[1] <= 7):
                        continue
                    if t in board and color_of(board[t]) == side:
                        continue
                    if t in board and board[t].upper() == "K":
                        continue
                    out.append((sq, t))
        elif piece in ("Q", "R"):
            dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            if piece == "Q":
                dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            for dr, df in dirs:
                t = (r + dr, f + df)
                while 0 <= t[0] <= 7 and 0 <= t[1] <= 7:
                    if t in board:
                        if color_of(board[t]) != side and board[t].upper() != "K":
                            out.append((sq, t))
                        break
                    out.append((sq, t))
                    t = (t[0] + dr, t[1] + df)
    return out


def apply_move(board, move):
    src, dst = move
    out = dict(board)
    piece = out.pop(src)
    out.pop(dst, None)
    out[dst] = piece
    return out


def legal_moves(board, side):
    out = []
    for mv in moves_for(board, side):
        child = apply_move(board, mv)
        if not is_attacked(child, king_square(child, side), other(side)):
            out.append(mv)
    return out


def in_check(board, side):
    return is_attacked(board, king_square(board, side), other(side))


def only_kings(board):
    return all(ch.upper() == "K" for ch in board.values())


def position_key(board, side):
    return (tuple(sorted(board.items())), side)


def forced(board, side, attacker, plies, history):
    moves = legal_moves(board, side)
    if not moves:
        return in_check(board, side) and other(side) == attacker
    key = position_key(board, side)
    if history.count(key) >= 3:
        return False
    if plies == 0:
        return False
    if only_kings(board):
        return False
    if side == attacker:
        for mv in moves:
            child = apply_move(board, mv)
            if forced(child, other(side), attacker, plies - 1, history + (position_key(child, other(side)),)):
                return True
        return False
    for mv in moves:
        child = apply_move(board, mv)
        if not forced(child, other(side), attacker, plies - 1, history + (position_key(child, other(side)),)):
            return False
    return True


def minimal_mate(board, side, attacker, max_plies):
    history = (position_key(board, side),)
    depth = 1
    while depth <= max_plies:
        if forced(board, side, attacker, depth, history):
            return depth
        depth += 2
    return None


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    mismatches = []
    for row in rows:
        board, side = parse_fen(row["fen"])
        strong_piece = next(ch for ch in board.values() if ch.upper() in "QR")
        attacker = color_of(strong_piece)
        assert side == attacker, f"accepted position should have the strong side to move: {row['fen']}"
        claimed = row["mate_ply_bound"]
        actual = minimal_mate(board, side, attacker, claimed)
        minimality = None
        if claimed > 1:
            minimality = minimal_mate(board, side, attacker, claimed - 2)
        ok = actual == claimed and minimality is None
        if not ok:
            mismatches.append(
                {
                    "fen": row["fen"],
                    "claimed": claimed,
                    "forced_at_claimed": actual,
                    "forced_below": minimality,
                }
            )
    result = {
        "positions": len(rows),
        "checked": len(rows) - len(mismatches),
        "mismatches": mismatches,
        "ok": not mismatches,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
