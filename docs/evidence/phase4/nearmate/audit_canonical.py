#!/usr/bin/env python3
"""Independent audit of the near-mate canonical keys and split.

This does not verify the mate search (that is the Rust verifier's job); it
re-derives the 8-way dihedral canonical key from each FEN in pure Python and
checks that:

  * the recorded canonical key matches;
  * accepted canonical keys are unique;
  * train and held-out canonical keys are disjoint per family;
  * every one of the 8 board symmetries of every position canonicalizes to the
    same key (so a symmetry equivalent cannot cross the split).

Usage: python3 audit_canonical.py runs/nearmate-v1/positions.jsonl
"""

import json
import sys
from collections import Counter


def parse_fen(fen):
    placement, side_to_move, *_ = fen.split()
    rows = placement.split("/")
    assert len(rows) == 8, f"bad FEN: {fen}"
    grid = {}
    for r, row in enumerate(rows):  # r = 0 is rank 8
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                grid[(7 - r, f)] = ch  # rank index 0..7
                f += 1
        assert f == 8, f"bad FEN: {fen}"
    return grid, side_to_move


def is_strong(ch):
    return ch.upper() in "QR"


def transform(t, r, f):
    return [
        (r, f),
        (f, 7 - r),
        (7 - r, 7 - f),
        (7 - f, r),
        (r, 7 - f),
        (7 - r, f),
        (f, r),
        (7 - f, 7 - r),
    ][t]


def mapped_grid(fen):
    grid, _ = parse_fen(fen)
    strong = {ch.isupper() for ch in grid.values() if is_strong(ch)}
    assert len(strong) == 1, f"expected exactly one strong side: {fen}"
    strong_is_white = next(iter(strong))
    # Map the strong side to uppercase (White), the other side to lowercase.
    return {
        sq: (ch.upper() if ch.isupper() == strong_is_white else ch.lower())
        for sq, ch in grid.items()
    }


def placement(mapped, t):
    cells = ["."] * 64
    for (r, f), ch in mapped.items():
        tr, tf = transform(t, r, f)
        cells[tr * 8 + tf] = ch
    return "/".join("".join(cells[r * 8 : (r + 1) * 8]) for r in range(7, -1, -1))


def fen_placement(placement_rows):
    out = []
    for row in placement_rows.split("/"):
        encoded = []
        empty = 0
        for ch in row:
            if ch == ".":
                empty += 1
            else:
                if empty:
                    encoded.append(str(empty))
                    empty = 0
                encoded.append(ch)
        if empty:
            encoded.append(str(empty))
        out.append("".join(encoded))
    return "/".join(out)


def canonical(fen):
    mapped = mapped_grid(fen)
    return min(placement(mapped, t) for t in range(8))


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    keys = [row["canonical_key"] for row in rows]
    duplicates = [k for k, n in Counter(keys).items() if n > 1]
    mismatches = [
        (row["fen"], row["canonical_key"], canonical(row["fen"]))
        for row in rows
        if canonical(row["fen"]) != row["canonical_key"]
    ]
    families = {}
    for family in sorted({row["family"] for row in rows}):
        train = {row["canonical_key"] for row in rows if row["family"] == family and row["split"] == "train"}
        held = {row["canonical_key"] for row in rows if row["family"] == family and row["split"] == "held_out"}
        families[family] = {
            "train": len(train),
            "held_out": len(held),
            "overlap": len(train & held),
        }
    transform_failures = []
    for row in rows:
        mapped = mapped_grid(row["fen"])
        for t in range(8):
            transformed_fen = fen_placement(placement(mapped, t)) + " w - - 0 1"
            if canonical(transformed_fen) != row["canonical_key"]:
                transform_failures.append((row["fen"], t, canonical(transformed_fen)))
    result = {
        "positions": len(rows),
        "unique_keys": len(set(keys)),
        "duplicates": duplicates,
        "canonical_mismatches": mismatches,
        "families": families,
        "transform_failures": transform_failures,
        "ok": not duplicates and not mismatches and not transform_failures
        and all(v["overlap"] == 0 for v in families.values()),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
