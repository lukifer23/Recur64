#!/usr/bin/env python3
"""Build pilot 4's canonically disjoint stage/validation sets.

The final test is the untouched 128 held-out positions from
`pilot3/corpus/positions.jsonl`. Every training/validation set is filtered by
canonical key against it (and validation is filtered against training) before
the stage files and validation JSONL are written.

Usage: python3 filter_sets.py <repo-root>
"""

import json
import sys
from pathlib import Path


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def dedupe(rows, exclude):
    out = []
    seen = set()
    for p in rows:
        k = p["canonical_key"]
        if k in exclude or k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def main(root):
    root = Path(root)
    base = root / "docs/evidence/phase4/nearmate"
    v2 = load(base / "pilot3/corpus/positions.jsonl")
    final = [p for p in v2 if p["split"] == "held_out"]
    final_keys = {p["canonical_key"] for p in final}
    val_all = [
        p
        for p in load(base / "pilot4/corpus/val/positions.jsonl")
        if p["split"] == "held_out"
    ]
    val = dedupe(val_all, final_keys)
    val_keys = {p["canonical_key"] for p in val}
    m1 = [
        p
        for p in load(base / "pilot4/corpus/m1/positions.jsonl")
        if p["split"] == "train"
    ]
    m3 = [
        p
        for p in load(base / "pilot4/corpus/m3/positions.jsonl")
        if p["split"] == "train" and p["mate_ply_bound"] == 3
    ]
    v2_train = [p for p in v2 if p["split"] == "train"]
    stage1 = dedupe(m1, final_keys | val_keys)
    stage2 = dedupe(m3, final_keys | val_keys)
    stage3 = dedupe(v2_train, final_keys | val_keys)
    out = base / "pilot4/corpus"
    with open(out / "validation.jsonl", "w") as f:
        for p in val:
            f.write(json.dumps(p) + "\n")
    for name, rows in [("stage1", stage1), ("stage2", stage2), ("stage3", stage3)]:
        with open(out / f"{name}-fens.txt", "w") as f:
            for p in rows:
                f.write(p["fen"] + "\n")
    result = {
        "final_test": len(final),
        "validation": len(val),
        "removed_from_validation": len(val_all) - len(val),
        "stage1": len(stage1),
        "stage2": len(stage2),
        "stage3": len(stage3),
        "ok": len(final) == 128 and len(val) == 120
        and (len(stage1), len(stage2), len(stage3)) == (134, 314, 345),
    }
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
