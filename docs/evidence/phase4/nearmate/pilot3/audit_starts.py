#!/usr/bin/env python3
"""Audit the pilot 3 staged start sets and matched control.

Usage: python3 audit_starts.py <repo-root>
"""

import json
import sys
from pathlib import Path

import tomllib


def main(root):
    root = Path(root)
    with open(root / "configs/experiments/nearmate-pilot3-treat.toml", "rb") as f:
        treat = tomllib.load(f)
    with open(root / "configs/experiments/nearmate-pilot3-control.toml", "rb") as f:
        control = tomllib.load(f)
    near = [
        json.loads(line)
        for line in open(root / "docs/evidence/phase4/nearmate/pilot3/corpus/positions.jsonl")
        if line.strip()
    ]
    train = {p["fen"] for p in near if p["split"] == "train"}
    held = {p["fen"] for p in near if p["split"] == "held_out"}
    ctrl = [
        json.loads(line)
        for line in open(
            root
            / "docs/evidence/phase4/nearmate/pilot3/control-set/control-positions.jsonl"
        )
        if line.strip()
    ]
    ctrl_set = {p["fen"] for p in ctrl}
    stages = treat.get("start_fens_stages", [])
    stage_info = []
    stage_ok = True
    for i, stage in enumerate(stages):
        fens = set(stage.get("fens", []))
        info = {
            "stage": i,
            "cycles": stage.get("cycles"),
            "fens": len(fens),
            "in_train": len(fens & train),
            "in_held_out": len(fens & held),
            "unknown": len(fens - train - held),
        }
        stage_ok = stage_ok and info["in_held_out"] == 0 and info["unknown"] == 0
        stage_info.append(info)
    cf = set(control.get("start_fens", []))
    audit_path = (
        root / "docs/evidence/phase4/nearmate/pilot3/control-set/audit-control.json"
    )
    audit = json.load(open(audit_path)) if audit_path.exists() else {"ok": None}
    result = {
        "treatment_stages": stage_info,
        "treatment_stage_cycles_sum": sum(s.get("cycles", 0) for s in stages),
        "treatment_cycles": treat.get("cycles"),
        "treatment_total_stage_fens": len(set().union(*(set(s.get("fens", [])) for s in stages))),
        "control_start_fens": len(cf),
        "control_in_control_set": len(cf & ctrl_set),
        "control_in_train": len(cf & train),
        "control_in_held_out": len(cf & held),
        "control_set_positions": len(ctrl_set),
        "control_audit_ok": audit.get("ok"),
        "snapshot_policy_treat": treat.get("snapshot_policy"),
        "snapshot_policy_control": control.get("snapshot_policy"),
        "fixed_updates_per_cycle": treat.get("fixed_updates_per_cycle"),
        "games_per_cycle": treat.get("games_per_cycle"),
        "cycles": treat.get("cycles"),
    }
    result["ok"] = (
        stage_ok
        and result["treatment_stage_cycles_sum"] == result["treatment_cycles"]
        and [s["fens"] for s in stage_info] == [52, 182, 384]
        and result["control_start_fens"] == 384
        and result["control_in_control_set"] == 384
        and result["control_in_train"] == 0
        and result["control_in_held_out"] == 0
        and result["control_audit_ok"] is True
        and result["snapshot_policy_treat"] == "always_candidate"
        and result["snapshot_policy_control"] == "always_candidate"
        and result["fixed_updates_per_cycle"] == 64
        and result["games_per_cycle"] == 64
        and result["cycles"] == 8
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
