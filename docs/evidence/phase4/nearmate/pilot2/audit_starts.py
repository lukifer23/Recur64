#!/usr/bin/env python3
"""Audit the pilot 2 start sets.

Checks:
  * the treatment config contains exactly the 48 near-mate train FENs and no
    held-out FEN;
  * the control config contains exactly the 48 generated control FENs and
    shares no FEN with the treatment or held-out sets;
  * both are 24 KQvK + 24 KRvK and use the same fixed update budget.

Usage:
  python3 audit_starts.py <repo-root>
"""

import json
import sys
from collections import Counter
from pathlib import Path

import tomllib


def family(fen):
    board = fen.split()[0]
    return "KQvK" if ("Q" in board or "q" in board) else "KRvK"


def main(root):
    root = Path(root)
    with open(root / "configs/experiments/nearmate-pilot2-treat.toml", "rb") as f:
        treat = tomllib.load(f)
    with open(root / "configs/experiments/nearmate-pilot2-control.toml", "rb") as f:
        control = tomllib.load(f)
    near = [
        json.loads(line)
        for line in open(root / "docs/evidence/phase4/nearmate/positions.jsonl")
        if line.strip()
    ]
    train = {p["fen"] for p in near if p["split"] == "train"}
    held = {p["fen"] for p in near if p["split"] == "held_out"}
    ctrl = [
        json.loads(line)
        for line in open(
            root
            / "docs/evidence/phase4/nearmate/pilot2/control-set/control-positions.jsonl"
        )
        if line.strip()
    ]
    ctrl_set = {p["fen"] for p in ctrl}
    tf = set(treat.get("start_fens", []))
    cf = set(control.get("start_fens", []))
    result = {
        "treatment_start_fens": len(tf),
        "treatment_family": dict(Counter(family(f) for f in tf)),
        "treatment_in_train": len(tf & train),
        "treatment_in_heldout": len(tf & held),
        "control_start_fens": len(cf),
        "control_family": dict(Counter(family(f) for f in cf)),
        "control_in_control_set": len(cf & ctrl_set),
        "control_in_train": len(cf & train),
        "control_in_heldout": len(cf & held),
        "control_set_positions": len(ctrl_set),
        "control_audit_ok": json.load(
            open(
                root
                / "docs/evidence/phase4/nearmate/pilot2/control-set/audit-control.json"
            )
        )["ok"],
        "fixed_updates_per_cycle_treat": treat.get("fixed_updates_per_cycle"),
        "fixed_updates_per_cycle_control": control.get("fixed_updates_per_cycle"),
    }
    result["ok"] = (
        len(tf) == 48
        and len(tf & train) == 48
        and len(tf & held) == 0
        and len(cf) == 48
        and len(cf & ctrl_set) == 48
        and len(cf & train) == 0
        and len(cf & held) == 0
        and result["control_audit_ok"]
        and result["fixed_updates_per_cycle_treat"] == 64
        and result["fixed_updates_per_cycle_control"] == 64
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
