"""Research-only real-checkpoint integration smoke test; no lottery advantage claim."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def prepare(game, csv):
    from of_lgbm_all_operator_e2e import read_real_csv, CONFIGS, pooled_row_features, CATEGORY_COLUMNS
    draws, second, cutoff = read_real_csv(csv, game)
    maximum, count, second_max = CONFIGS[game]
    # Bounded smoke-test anchors, but each row includes full prior-history features.
    areas = [("first", draws, maximum)]
    if second_max:
        areas.append(("second", [(n,) for n in second], second_max))
    for name, history, size in areas:
        starts = list(range(max(20, len(history)-16), len(history)+1))
        records = [[pooled_row_features(history[:i], n, size) for n in range(1,size+1)] for i in starts]
        columns = [k for k in records[0][0] if k not in CATEGORY_COLUMNS]
        x = np.array([[[r[k] for k in columns] for r in group] for group in records], dtype=float)
        y = np.array([[int(n in history[i]) for n in range(1,size+1)] for i in starts[:-1]])
        np.savez(name+".npz", x=x, y=y, starts=starts)
    Path("source.json").write_text(json.dumps({"game":game,"cutoff":cutoff,"history_draws":len(draws),"data_sha256":digest(csv)}))

def infer():
    import os
    import torch
    import ldm_limix
    from ldm_limix import LimiXPredictor
    from huggingface_hub import hf_hub_download
    from importlib.metadata import version
    os.environ.update(RANK="0",WORLD_SIZE="1",MASTER_ADDR="127.0.0.1",MASTER_PORT="29500")
    checkpoint = hf_hub_download(repo_id="stable-ai/LimiX-2-1016", filename="LimiX-2-1016.ckpt")
    config = Path(ldm_limix.__file__).parent / "config" / "cls_default_noretrieval_v2.json"
    model = LimiXPredictor(device=torch.device("cpu"),model_path=checkpoint,inference_config=str(config),mix_precision=False,use_data_cache=False,seed=42)
    for path in sorted(Path(".").glob("*.npz")):
        if path.stem not in ("first","second"): continue
        d = np.load(path)
        x,y=d["x"],d["y"]
        results=[]
        for i in range(10,len(x)):
            context=x[i-10:i].reshape(-1,x.shape[-1])
            labels=y[i-10:i].reshape(-1)
            assert set(labels)=={0,1}
            p=np.asarray(model.predict(context,labels,x[i],task_type="Classification"))
            assert p.shape==(x.shape[1],2) and np.isfinite(p).all()
            assert np.all((p>=0)&(p<=1)) and np.allclose(p.sum(axis=1),1,atol=1e-4)
            results.append(p[:,1])
        np.save(path.stem+"_prob.npy",np.array(results))
    Path("model.json").write_text(json.dumps({"checkpoint":"stable-ai/LimiX-2-1016","checkpoint_sha256":digest(checkpoint),"package":version("ldm-limix"),"device":"cpu"}))

def finish(game,csv):
    import pandas as pd
    from of_lgbm_all_operator_e2e import read_real_csv, CONFIGS, pooled_row_features, feature_frame, audit_and_score
    from of_lgbm_ticket_selection import select_ticket
    draws,second,cutoff=read_real_csv(csv,game)
    maximum,count,second_max=CONFIGS[game]
    source=json.loads(Path("source.json").read_text())
    assert source["data_sha256"]==digest(csv)
    evidence={}
    for name,history,size in [("first",draws,maximum)]+([("second",[(n,) for n in second],second_max)] if second_max else []):
        d=np.load(name+".npz")
        probs=np.load(name+"_prob.npy")
        starts=d["starts"][10:]
        assert len(starts)==len(probs) and starts[-1]==len(history)
        frames=[]
        for i,p in zip(starts,probs):
            records=[pooled_row_features(history[:i],n,size) for n in range(1,size+1)]
            for row,v in zip(records,p): row["limix_probability"]=float(v)
            frames.extend(records)
        all_rows=feature_frame(frames)
        train=all_rows.iloc[:-size].copy()
        current=all_rows.iloc[-size:].copy().reset_index(drop=True)
        labels=pd.Series(d["y"][10:].reshape(-1),name="drawn")
        assert len(train)==len(labels)
        scores,audit=audit_and_score(train,labels,current,size,"limix_"+name)
        assert audit["operator_families_in_model"]==23
        if name=="first":
            ticket,selection=select_ticket(scores,draws,count,maximum)
            assert len(ticket)==count and len(set(ticket))==count
            assert selection["candidate_combinations"]==(56 if game=="539" else 28)
            evidence["exact_candidates"]=selection["candidate_combinations"]
        else:
            assert 1<=int(np.argmax(scores))+1<=8
        evidence[name]={"audit":audit,"causal_training_anchors":len(starts)-1,"limix_feature_used":True}
    result={"source":source,"model":json.loads(Path("model.json").read_text()),"integration":evidence,"bounded_smoke_test":True,"official_data_verified":False,"predictive_advantage_verified":False}
    Path("limix-evidence.json").write_text(json.dumps(result,indent=2))
    print("PASS: real LimiX checkpoint -> OpenFE -> LightGBM -> exact search")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","infer","finish"])
    p.add_argument("--game",choices=["power","lotto","539"])
    p.add_argument("--csv")
    a=p.parse_args()
    if a.stage=="infer": infer()
    elif a.stage=="prepare": prepare(a.game,a.csv)
    else: finish(a.game,a.csv)
