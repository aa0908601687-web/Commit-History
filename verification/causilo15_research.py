"""Opt-in, local-only Causilo research comparison; never changes ticket scores."""
import argparse, json, hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss
from openfepp_v3_runner import CONFIGS, read_real_csv, train_and_current_pooled
from openfepp_v3_compat import fit_transform
from lightgbm import LGBMClassifier
from causilo import CausiloClassifier

def run(game, csv_path, context_draws=100, holdout_draws=5):
    maximum, _, _ = CONFIGS[game]
    draws, _, cutoff = read_real_csv(csv_path, game)
    if context_draws < 20 or holdout_draws < 1 or len(draws) < context_draws+holdout_draws+20:
        raise ValueError("insufficient history")
    reports=[]
    for end in range(len(draws)-holdout_draws,len(draws)):
        prior=draws[:end]
        train,y,current,anchors=train_and_current_pooled(prior,maximum)
        # Same limited context and transforms for both models, no future outcomes.
        train=train.iloc[-context_draws*maximum:].reset_index(drop=True)
        y=y.iloc[-context_draws*maximum:].reset_index(drop=True)
        current=current.reset_index(drop=True)
        from openfepp_v3_runner import CATEGORY_COLUMNS
        a,b,_=fit_transform(train,y,current,CATEGORY_COLUMNS,int(context_draws*.8)*maximum)
        # Encode categories using context only, with a missing marker for unknowns.
        for col in CATEGORY_COLUMNS:
            levels={v:i for i,v in enumerate(sorted(a[col].dropna().astype(str).unique()))}
            a[col]=a[col].astype(str).map(levels).fillna(-1).astype(float)
            b[col]=b[col].astype(str).map(levels).fillna(-1).astype(float)
        actual=np.array([int(n in draws[end]) for n in range(1,maximum+1)])
        scores={}
        for name,model in (("causilo",CausiloClassifier(n_estimators=4,random_state=42,device="cpu")),("lightgbm",LGBMClassifier(n_estimators=35,num_leaves=7,max_depth=3,random_state=20261115,n_jobs=1,verbosity=-1))):
            model.fit(a,y)
            p=np.asarray(model.predict_proba(b))[:,list(model.classes_).index(1)]
            if len(p)!=maximum or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise RuntimeError("invalid probabilities")
            scores[name]={"brier":float(brier_score_loss(actual,p)),"log_loss":float(log_loss(actual,p,labels=[0,1]))}
        scores["uniform"]={"brier":float(brier_score_loss(actual,np.full(maximum,actual.sum()/maximum)))}
        reports.append(scores)
    return {"game":game,"cutoff":cutoff,"history_draws":len(draws),"context_draws":context_draws,"holdout_draws":holdout_draws,"versions":{p:version(p) for p in ("causilo","torch","lightgbm")},"csv_sha256":hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),"folds":reports,"primary_weight_changed":False,"research_only":True,"official_data_verified":False,"predictive_advantage_verified":False}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game",choices=tuple(CONFIGS),required=True)
    p.add_argument("--csv",required=True)
    p.add_argument("--context-draws",type=int,default=100)
    p.add_argument("--holdout-draws",type=int,default=5)
    p.add_argument("--output",required=True)
    p.add_argument("--accept-research-license",action="store_true")
    a=p.parse_args()
    if not a.accept_research_license: p.error("review model license and explicitly accept research-only use")
    result=run(a.game,a.csv,a.context_draws,a.holdout_draws)
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
