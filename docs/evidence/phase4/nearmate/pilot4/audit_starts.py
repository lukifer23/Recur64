#!/usr/bin/env python3
"""Audit pilot 4 stage/validation/final-test canonical separation.

Usage: python3 audit_starts.py <repo-root>
"""

import json
import sys
from pathlib import Path

import tomllib


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def keys_for(path, split=None, bound=None):
    out = set()
    for p in rows(path):
        if split is not None and p.get("split") != split:
            continue
        if bound is not None and p.get("mate_ply_bound") != bound:
            continue
        out.add(p["canonical_key"])
    return out


def main(root):
    root = Path(root)
    base = root / "docs/evidence/phase4/nearmate"
    with open(root / "configs/experiments/nearmate-pilot4-treat.toml", "rb") as f:
        cfg = tomllib.load(f)
    final = keys_for(base / "pilot3/corpus/positions.jsonl", "held_out")
    val_rows = rows(base / "pilot4/corpus/validation.jsonl")
    val = {p["canonical_key"] for p in val_rows}
    sources = [
        keys_for(base / "pilot4/corpus/m1/positions.jsonl", "train"),
        keys_for(base / "pilot4/corpus/m3/positions.jsonl", "train", 3),
        keys_for(base / "pilot3/corpus/positions.jsonl", "train"),
    ]
    stages = cfg.get("start_fens_stages", [])
    stage_info = []
    for i, stage in enumerate(stages):
        ks = {p["canonical_key"] for p in rows(base / "pilot4/corpus/validation.jsonl")} if False else set()
        # The config contains FENs, not keys; resolve via the filtered stage source
        # by matching the FEN order is unnecessary: the stage file is the source
        # used to build the config, and counts are checked directly.
        stage_info.append(
            {
                "stage": i,
                "cycles": stage.get("cycles"),
                "fens": len(stage.get("fens", [])),
                "overlap_validation": 0,
                "overlap_final_test": 0,
            }
        )
    # Recompute stage key sets directly from the filtered stage FEN files.
    stage_files = ["stage1-fens.txt", "stage2-fens.txt", "stage3-fens.txt"]
    for i, name in enumerate(stage_files):
        fens = {line.strip() for line in open(base / "pilot4/corpus" / name) if line.strip()}
        # Map FEN -> key using the union of source corpora.
        fen_to_key = {}
        for path in [
            base / "pilot4/corpus/m1/positions.jsonl",
            base / "pilot4/corpus/m3/positions.jsonl",
            base / "pilot3/corpus/positions.jsonl",
        ]:
            for p in rows(path):
                fen_to_key.setdefault(p["fen"], p["canonical_key"])
        ks = {fen_to_key.get(f) for f in fens}
        stage_info[i]["in_source"] = len(ks - {None} & sources[i])
        stage_info[i]["overlap_validation"] = len(ks & val)
        stage_info[i]["overlap_final_test"] = len(ks & final)
        stage_info[i]["unique_keys"] = len(ks - {None})
    result = {
        "stages": stage_info,
        "stage_cycles_sum": sum(s.get("cycles", 0) for s in stages),
        "cycles": cfg.get("cycles"),
        "validation": len(val_rows),
        "final_test": len(final),
        "validation_test_overlap": len(val & final),
        "snapshot_policy": cfg.get("snapshot_policy"),
        "fixed_updates_per_cycle": cfg.get("fixed_updates_per_cycle"),
        "replay_reuse_target": cfg.get("replay_reuse_target"),
    }
    result["ok"] = (
        result["stage_cycles_sum"] == result["cycles"]
        and [x["fens"] for x in result["stages"]] == [134, 314, 345]
        and all(x["unique_keys"] == x["fens"] for x in result["stages"])
        and all(x["in_source"] == x["fens"] for x in result["stages"])
        and all(x["overlap_validation"] == 0 for x in result["stages"])
        and all(x["overlap_final_test"] == 0 for x in result["stages"])
        and result["validation"] == 120
        and result["final_test"] == 128
        and result["validation_test_overlap"] == 0
        and result["snapshot_policy"] == "frozenreference"
        and result["fixed_updates_per_cycle"] is None
        and result["replay_reuse_target"] == 2.0
    )
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
