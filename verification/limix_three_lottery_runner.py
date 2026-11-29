"""Explicit checkpoint required; no fallback or claim of 1016 provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from limix_probability_bridge import add_probabilities
from openfepp_v3_runner import CONFIGS, CATEGORY_COLUMNS, read_real_csv, train_and_current_pooled, audit_and_score
from of_lgbm_ticket_selection import select_ticket

def run_zone(draws, maximum, count, predictor):
    train, labels, current, ends = train_and_current_pooled(draws, maximum)
    # Encode categories using their fixed numeric string values; no label encoding.
    def numeric(frame):
        return frame.assign(**{c: frame[c].astype(str).astype(float) for c in CATEGORY_COLUMNS})
    a, y, b = add_probabilities(numeric(train), labels, numeric(current), maximum, predictor)
    # Restore original categorical columns for the V3 operator engine.
    train = train.iloc[-len(a):].copy()
    current = current.copy()
    train["limix_probability"] = a["limix_probability"].to_numpy()
    current["limix_probability"] = b["limix_probability"].to_numpy()
    scores, audit = audit_and_score(train, pd.Series(y, index=train.index), current, maximum, "limix_three_view")
    ticket, selection = select_ticket(scores, draws, count, maximum)
    return {"ticket": [int(n) for n in ticket], "audit": audit, "selection": selection,
            "limix_probabilities": b["limix_probability"].tolist()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=tuple(CONFIGS))
    p.add_argument("--csv", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    digest = hashlib.sha256()
    with Path(args.checkpoint).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest() != args.sha256.lower():
        raise ValueError("checkpoint SHA-256 mismatch")
    from ldm_limix import LimiXPredictor
    import torch
    import os
    for key, value in {'RANK':'0','WORLD_SIZE':'1','MASTER_ADDR':'127.0.0.1','MASTER_PORT':'29500'}.items():
        os.environ.setdefault(key, value)
    predictor = LimiXPredictor(device=torch.device(args.device), model_path=args.checkpoint, inference_config=args.config)
    draws, second, cutoff = read_real_csv(args.csv, args.game)
    maximum, count, second_max = CONFIGS[args.game]
    first = run_zone(draws, maximum, count, predictor)
    # Preserve the existing second-zone baseline; not a LimiX result.
    second_pick = max(range(1, second_max+1), key=lambda n: (0.6*second[-10:].count(n)+0.4*second[-20:].count(n), -n)) if second_max else None
    print(json.dumps({"game": args.game, "cutoff": cutoff, "checkpoint_sha256": digest.hexdigest(), "checkpoint_version_independently_verified": False, "first": first, "second": second_pick, "second_zone_model": "frequency baseline" if second_max else None}, default=str))

if __name__ == "__main__":
    main()
