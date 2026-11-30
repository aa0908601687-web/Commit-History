#!/usr/bin/env python3
"""Independent V3-inspired feature pipeline; not upstream OpenFE++ or exact parity."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from openfepp_v3_compat import OPERATORS, fit_transform
from lightgbm import LGBMClassifier

import csv
import hashlib
from of_lgbm_ticket_selection import select_ticket
from of_lgbm_real_history_gate import audit_csv

CONFIGS = {"power": (38, 6, 8), "lotto": (49, 6, None), "539": (39, 5, None)}


def read_real_csv(csv_path, kind):
    """Strict chronological and range validation, independent of retired optimizers."""
    maximum, count, second_max = CONFIGS[kind]
    # Enforce exact sequence, year rollover, ranges and dates when supplied.
    audit_csv(csv_path, kind, min_rows=25)
    rows, second_rows = [], []
    previous = -1
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"draw_id", "first"} | ({"second"} if second_max else set())
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"required CSV columns: {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            try:
                draw_id = int(row["draw_id"])
                first = tuple(sorted(int(v) for v in row["first"].replace(",", " ").split()))
                second = int(row["second"]) if second_max else None
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"invalid CSV on line {line}") from exc
            if draw_id <= previous:
                raise ValueError(f"non-increasing draw ID on line {line}")
            if len(first) != count or len(set(first)) != count or not all(1 <= n <= maximum for n in first):
                raise ValueError(f"invalid first-zone numbers on line {line}")
            if second_max and not (1 <= second <= second_max):
                raise ValueError(f"invalid second-zone number on line {line}")
            rows.append(first)
            if second_max:
                second_rows.append(second)
            previous = draw_id
    if len(rows) < 25:
        raise ValueError("at least 25 completed draws are required")
    return rows, second_rows, str(previous)

VIEW_ANCHORS = {"latest_10": 10, "latest_20": 20, "full_archive": None}
# No fixed three-view score-fusion coefficients. Each forecast uses earlier draws only.
CATEGORY_COLUMNS = ("parity_group", "number_band", "recency_group")
EXPECTED_OPERATORS = frozenset((
    "freq", "abs", "log", "sqrt", "square", "sigmoid", "round",
    "residual", "min", "max", "+", "-", "*", "/",
    "GroupByThenMin", "GroupByThenMax", "GroupByThenMean",
    "GroupByThenMedian", "GroupByThenStd", "GroupByThenRank",
    "Combine", "CombineThenFreq", "GroupByThenNUnique",
))


def supported_operators():
    actual=set(OPERATORS)
    if actual != EXPECTED_OPERATORS: raise RuntimeError('registry mismatch')
    return actual

def row_features(history, n, maximum, view):
    """Use only prior completed draws: latest 10, latest 20, or complete history."""
    if view not in VIEW_ANCHORS:
        raise ValueError(f"unknown OF-LGBM view: {view}")
    last10, last20 = history[-10:], history[-20:]
    scoped = {"latest_10": last10, "latest_20": last20, "full_archive": history}[view]
    gap = next((age for age, draw in enumerate(reversed(scoped), 1) if n in draw),
               len(scoped) + 1)
    recency = min(gap // 3, 4)
    hits = sum(n in d for d in scoped)
    result = {
        "number": float(n), "scaled": float(n / maximum),
        "odd": float(n % 2),
        "view_frequency": float(hits / len(scoped)),
        "gap_view": float(gap),
        "repeat_last": float(n in history[-1]),
        "parity_group": str(n % 2),
        "number_band": str((n - 1) // 10),
        "recency_group": str(recency),
    }
    if view != "latest_10":
        result["freq20"] = float(sum(n in d for d in last20))
    if view != "latest_20":
        result["freq10"] = float(sum(n in d for d in last10))
    if view == "full_archive":
        result["historical_count"] = float(hits)
        result["historical_draws"] = float(len(scoped))
        result["decay20"] = float(
            sum((i + 1) * (n in d) for i, d in enumerate(last20)) / 210
        )
    return result


def causal_view_weights(draws, maximum, calibration_draws=30):
    """Fit view fusion from past-only one-step frequency baselines (research heuristic).

    This calibration does NOT evaluate LightGBM itself and is not a validated
    optimal ML ensemble. All targets precede the draw being forecast.
    """
    names = tuple(VIEW_ANCHORS)
    starts = range(max(20, len(draws) - calibration_draws), len(draws))
    errors = {name: 0.0 for name in names}
    used = 0
    for end in starts:
        prior = draws[:end]
        target = set(draws[end])
        for name in names:
            limit = VIEW_ANCHORS[name]
            history = prior[-limit:] if limit is not None else prior
            counts = {n: sum(n in row for row in history) for n in range(1, maximum + 1)}
            # Laplace smoothing and a proper Brier loss on the next historical draw.
            errors[name] += sum(((counts[n] + 1) / (len(history) + 2) - int(n in target)) ** 2
                                for n in range(1, maximum + 1)) / maximum
        used += 1
    if not used:
        return {name: 1.0 / len(names) for name in names}
    losses = {name: errors[name] / used for name in names}
    best = min(losses.values())
    strengths = {name: math.exp(-30.0 * (losses[name] - best)) for name in names}
    total = sum(strengths.values())
    return {name: strengths[name] / total for name in names}


def feature_frame(records):
    frame = pd.DataFrame(records)
    for col in CATEGORY_COLUMNS:
        frame[col] = frame[col].astype("category")
    return frame


def anchors(total, view):
    # 20 completed draws warm up the 20-draw feature window.
    # All eligible prior historical training anchors are used (no 100-anchor cap).
    ends = list(range(20, total))
    limit = VIEW_ANCHORS[view]
    return ends[-limit:] if limit is not None else ends


def train_and_current(draws, maximum, count, view):
    x, y = [], []
    ends = anchors(len(draws), view)
    for end in ends:
        for n in range(1, maximum + 1):
            x.append(row_features(draws[:end], n, maximum, view))
            y.append(int(n in draws[end]))
    current = [row_features(draws, n, maximum, view) for n in range(1, maximum + 1)]
    train = feature_frame(x)
    test = feature_frame(current)
    if len(ends) < 5 or set(y) != {0, 1}:
        raise RuntimeError("at least five labeled historical anchors are required")
    for col in CATEGORY_COLUMNS:
        categories = sorted(set(train[col].cat.categories) | set(test[col].cat.categories))
        dtype = pd.CategoricalDtype(categories=categories)
        train[col], test[col] = train[col].astype(dtype), test[col].astype(dtype)
    return train, pd.Series(y, name="drawn"), test, ends



def pooled_row_features(history, n, maximum):
    """One feature row per number, with all three past-only perspectives."""
    base = row_features(history, n, maximum, "full_archive")
    for view in ("latest_10", "latest_20"):
        view_row = row_features(history, n, maximum, view)
        for key, value in view_row.items():
            if key not in CATEGORY_COLUMNS:
                base[f"{view}__{key}"] = value
    return base


def train_and_current_pooled(draws, maximum):
    """Train one model on causally assembled 10/20/all-history features."""
    ends = anchors(len(draws), "full_archive")
    x, y = [], []
    for end in ends:
        prior = draws[:end]
        for n in range(1, maximum + 1):
            x.append(pooled_row_features(prior, n, maximum))
            y.append(int(n in draws[end]))
    current = [pooled_row_features(draws, n, maximum) for n in range(1, maximum + 1)]
    train, test = feature_frame(x), feature_frame(current)
    if len(ends) < 5 or set(y) != {0, 1}:
        raise RuntimeError("at least five labeled historical anchors are required")
    for col in CATEGORY_COLUMNS:
        categories = sorted(set(train[col].cat.categories) | set(test[col].cat.categories))
        dtype = pd.CategoricalDtype(categories=categories)
        train[col], test[col] = train[col].astype(dtype), test[col].astype(dtype)
    return train, pd.Series(y, name="drawn"), test, ends


def audit_and_score(train, labels, current, maximum, view):
    supported_operators()
    n_anchors=len(train)//maximum
    split_anchors=max(1,min(n_anchors-1,int(n_anchors*0.8)))
    a,b,audit=fit_transform(train,labels,current,CATEGORY_COLUMNS,split_anchors*maximum)
    model=LGBMClassifier(n_estimators=35,num_leaves=7,max_depth=3,random_state=20261115,n_jobs=1,verbosity=-1)
    model.fit(a,labels)
    scores=model.predict_proba(b)[:,1]
    if len(scores)!=maximum or not np.isfinite(scores).all(): raise RuntimeError("invalid scores")
    return scores,{**audit,"chronological_train_anchors":split_anchors,"chronological_validation_anchors":n_anchors-split_anchors}


def read_sqlite_history(csv_path, game, db_path):
    """Audit authoritative CSV, then consume only the matching SQLite snapshot."""
    from sqlite_three_games import connect, dataframe, load_csv
    expected, digest = load_csv(csv_path, game)
    audit_csv(csv_path, game, min_rows=25)
    db = connect(db_path)
    try:
        meta = db.execute("SELECT sha256,row_count FROM sources WHERE game=?", (game,)).fetchone()
        if meta != (digest, len(expected)):
            raise ValueError("SQLite source digest/count mismatch")
        from sqlite_three_games import history
        if history(db, game) != expected:
            raise ValueError("SQLite history differs from audited source")
        frame = dataframe(db, game)
        for n in (10,20):
            if not dataframe(db, game, n).reset_index(drop=True).equals(frame.tail(n).reset_index(drop=True)):
                raise ValueError("SQLite view mismatch")
        draws = [tuple(map(int, v.split())) for v in frame["first"]]
        second = frame["second"].astype(int).tolist() if game == "power" else []
        return draws, second, str(frame.iloc[-1]["draw_id"]).lstrip("0")
    finally:
        db.close()


def run(game, csv_path=None, db_path=None):
    maximum, count, second_max = CONFIGS[game]
    if db_path:
        if not csv_path:
            raise ValueError("SQLite mode requires authoritative CSV for verification")
        draws, second, cutoff = read_sqlite_history(csv_path, game, db_path)
    elif csv_path:
        draws, second, cutoff = read_real_csv(csv_path, game)
    else:
        rng = random.Random(20261115 + maximum)
        draws = [tuple(sorted(rng.sample(range(1, maximum + 1), count))) for _ in range(30)]
        second, cutoff = [], None
    if len(draws) < 25:
        raise RuntimeError("at least 16 completed draws needed")
    train, labels, current, ends = train_and_current_pooled(draws, maximum)
    fused, audit = audit_and_score(train, labels, current, maximum, "learned_three_view")
    audits = {"learned_three_view": {**audit, "anchor_count": len(ends)}}
    if not np.isfinite(fused).all():
        raise RuntimeError("invalid pooled three-view LightGBM scores")
    ticket, selection_audit = select_ticket(fused, draws, count, maximum)
    second_pick = None
    if second_max:
        second_pick = max(
            range(1, second_max + 1),
            key=lambda n: (0.6 * sum(x == n for x in second[-10:]) +
                           0.4 * sum(x == n for x in second[-20:]), -n)
        ) if csv_path else 1
    output = {
        "system": "independent OpenFE++ V3-inspired 23-family compatibility research E2E",
        "official_openfepp_implementation": False,
        "original_openfe_runtime_required": False,
        "game": game, "first_zone": sorted(ticket), "second_zone": second_pick,
        "three_view_weights": None, "view_weight_policy": "single_lightgbm_learned_pooled_features_no_brier_selection", "per_view_audits": audits,
        "openfe_23_operator_candidate_enablement": True,
        "openfe_23_operator_execution_verified": True,
        "all_23_operator_families_passed_to_lightgbm": True,
        "lightgbm_trained_and_scored": True,
        "exact_candidates": selection_audit["candidate_combinations"],
        "selection_audit": selection_audit,
        "history_draws": len(draws), "data_cutoff": cutoff,
        "feature_window_lengths": [10, 20], "full_archive_training_anchors": len(draws) - 20,
        "history_source": "SQLite audited against repository CSV; official external verification pending" if db_path else ("repository CSV; official external verification pending" if csv_path else "deterministic synthetic fixture"),
        "sqlite_history_used": bool(db_path),
        "synthetic_data": not bool(csv_path),
        "official_data_verified": False,
        "out_of_sample_predictive_advantage_verified": False,
        "second_zone_model": "recent 10/20 frequency baseline; not OpenFE/LightGBM" if second_max else None,
    }
    if csv_path:
        import hashlib
        output["data_sha256"] = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    assert len(output["first_zone"]) == count
    assert len(set(output["first_zone"])) == count
    assert all(1 <= n <= maximum for n in output["first_zone"])
    assert all(a["operator_families_in_model"] == 23 for a in audits.values())
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=tuple(CONFIGS), default="power")
    p.add_argument("--csv", help="chronological verified-format historical lottery CSV")
    p.add_argument("--sqlite-db", help="verified SQLite snapshot; requires --csv")
    p.add_argument("--output", help="write JSON evidence to disk")
    args = p.parse_args()
    result = run(args.game, args.csv, args.sqlite_db)
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
