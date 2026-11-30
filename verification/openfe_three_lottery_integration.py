"""Independent synthetic-data integration test for three lottery configurations.
Not a prediction accuracy or live official data verification.
"""
import json
import random
from itertools import combinations
import numpy as np
import pandas as pd
from openfe import OpenFE, transform
from lightgbm import LGBMClassifier

CONFIGS = {"power": (38, 6, 8), "lotto": (49, 6, None), "539": (39, 5, None)}

def features(history, n, max_number):
    last5, last10 = history[-5:], history[-10:]
    return {"number": float(n), "scaled": n/max_number,
            "freq5": float(sum(n in d for d in last5)),
            "freq10": float(sum(n in d for d in last10)),
            "odd": float(n % 2),
            "gap": float(next((i for i,d in enumerate(reversed(last10),1) if n in d),11))}

def run(kind):
    maximum, count, second_max = CONFIGS[kind]
    rng = random.Random(20261114 + maximum)
    draws = [tuple(sorted(rng.sample(range(1, maximum+1), count))) for _ in range(18)]
    # Three independently trained historical perspectives. Every row uses only
    # completed draws preceding its label. The archive view uses all anchors;
    # no prediction feature looks back beyond ten draws.
    views = {"latest_5": 5, "latest_10": 10, "full_archive": None}
    weights = {"latest_5": 0.35, "latest_10": 0.35, "full_archive": 0.30}
    by_view, feature_counts, anchor_counts = {}, {}, {}
    for view, anchor_limit in views.items():
        ends = list(range(10, len(draws)))
        if anchor_limit is not None:
            ends = ends[-anchor_limit:]
        x, y = [], []
        for anchor in ends:
            for number in range(1, maximum+1):
                row = features(draws[:anchor], number, maximum)
                # Preserve distinct 5/10 feature sets for the short views.
                if view == "latest_5":
                    row.pop("freq10")
                    row.pop("gap")
                elif view == "latest_10":
                    row.pop("freq5")
                x.append(row)
                y.append(int(number in draws[anchor]))
        train = pd.DataFrame(x)
        labels = pd.Series(y)
        current_rows = []
        for number in range(1, maximum+1):
            row = features(draws, number, maximum)
            if view == "latest_5":
                row.pop("freq10")
                row.pop("gap")
            elif view == "latest_10":
                row.pop("freq5")
            current_rows.append(row)
        current = pd.DataFrame(current_rows)
        assert set(labels.unique()) == {0, 1}
        generated = OpenFE().fit(data=train,label=labels,task="classification",n_jobs=1,verbose=False)
        chosen = generated[:2]
        if chosen:
            train, current = transform(train,current,chosen,n_jobs=1)
        model = LGBMClassifier(n_estimators=25,num_leaves=7,max_depth=3,random_state=20261114,n_jobs=1,verbosity=-1)
        model.fit(train, labels)
        probabilities = model.predict_proba(current)[:,1]
        assert len(probabilities)==maximum and np.isfinite(probabilities).all()
        by_view[view] = probabilities
        feature_counts[view] = {"generated":len(generated),"selected":len(chosen)}
        anchor_counts[view] = len(ends)
    assert abs(sum(weights.values())-1.0)<1e-12
    scores = sum(weights[view]*by_view[view] for view in views)
    assert np.allclose(scores,0.35*by_view["latest_5"]+0.35*by_view["latest_10"]+0.30*by_view["full_archive"])
    assert len(scores)==maximum and np.isfinite(scores).all()
    pool = sorted(range(1,maximum+1),key=lambda n:(-scores[n-1],n))[:8]
    # Exact enumerated optimum under linear score objective and fixed cardinality.
    candidates = list(combinations(pool,count))
    exact = max(candidates,key=lambda c:(sum(float(scores[n-1]) for n in c),tuple(-n for n in c)))
    assert len(candidates) == (28 if count == 6 else 56)
    assert all(sum(scores[n-1] for n in exact) >= sum(scores[n-1] for n in candidate) - 1e-12 for candidate in candidates)
    output={"game":kind,"first_zone":sorted(exact),"second_zone":1 if second_max else None,
            "history_source":"deterministic synthetic fixture","history_draws":len(draws),
            "three_view_weights":weights,"view_anchor_counts":anchor_counts,
            "view_feature_counts":feature_counts,"three_view_fusion_executed":True,
            "lightgbm_trained":True,"exact_optimality_verified":True,
            "exact_candidates":len(candidates),"official_data_verified":False}
    assert len(output["first_zone"])==count
    assert all(1<=n<=maximum for n in output["first_zone"])
    if second_max: assert 1<=output["second_zone"]<=second_max
    return output

if __name__=="__main__":
    print(json.dumps([run(name) for name in CONFIGS],ensure_ascii=False))
