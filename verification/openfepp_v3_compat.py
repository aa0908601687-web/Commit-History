"""Independent 23-family research implementation; not official OpenFE++ or API parity."""
import numpy as np
import pandas as pd

OPERATORS = ("freq","abs","log","sqrt","square","sigmoid","round","residual","min","max","+","-","*","/","GroupByThenMin","GroupByThenMax","GroupByThenMean","GroupByThenMedian","GroupByThenStd","GroupByThenRank","Combine","CombineThenFreq","GroupByThenNUnique")

def evaluate(op, ref, frame, a, b, c, d):
    x = frame[a].astype(float)
    y = frame[b].astype(float)
    group = frame[c].astype(str)
    if op == "freq":
        return frame[c].map(ref[c].value_counts()).astype(float)
    if op == "abs": return x.abs()
    if op == "log": return np.log1p(x.abs())
    if op == "sqrt": return np.sqrt(x.abs())
    if op == "square": return x*x
    if op == "sigmoid": return 1/(1+np.exp(-x.clip(-60,60)))
    if op == "round": return x.round()
    if op == "residual": return x-np.floor(x)
    if op == "min": return np.minimum(x,y)
    if op == "max": return np.maximum(x,y)
    if op == "+": return x+y
    if op == "-": return x-y
    if op == "*": return x*y
    if op == "/": return x/y.replace(0,np.nan)
    if op == "Combine" or op == "CombineThenFreq":
        key = group + "|" + frame[d].astype(str)
        refkey = ref[c].astype(str) + "|" + ref[d].astype(str)
        if op == "CombineThenFreq": return key.map(refkey.value_counts()).astype(float)
        lookup = {v:i for i,v in enumerate(sorted(refkey.unique()))}
        return key.map(lookup).astype(float)
    groups = ref.assign(_g=ref[c].astype(str)).groupby("_g")[a]
    if op == "GroupByThenRank":
        out = pd.Series(np.nan,index=frame.index,dtype=float)
        for key, vals in groups:
            mask = group == key
            sorted_vals = np.sort(vals.dropna().to_numpy(dtype=float))
            if len(sorted_vals):
                out.loc[mask] = np.searchsorted(sorted_vals,x.loc[mask],side="right")/len(sorted_vals)
        return out
    agg = {"GroupByThenMin":"min","GroupByThenMax":"max","GroupByThenMean":"mean","GroupByThenMedian":"median","GroupByThenStd":"std","GroupByThenNUnique":"nunique"}
    if op not in agg: raise ValueError(op)
    return group.map(groups.agg(agg[op])).astype(float)

def candidates(train, categories):
    numeric = [k for k in train if k not in categories]
    for op in OPERATORS:
        for i in range(min(4,len(numeric)-1)):
            yield (op,numeric[i],numeric[i+1],categories[i%len(categories)],categories[(i+1)%len(categories)])

def vector(spec, ref, frame):
    v = pd.Series(evaluate(spec[0],ref,frame,*spec[1:]),index=frame.index,dtype=float)
    return v.replace([np.inf,-np.inf],np.nan)

def fit_transform(train, labels, current, categories, split):
    # Candidate ranking uses earlier rows only. Group statistics for each
    # chronological training block use only strictly earlier reference rows.
    # The first block uses its own features only for rowwise ops, no group lookahead.
    ref=train.iloc[:split]
    ranked={}
    for spec in candidates(train,categories):
        v=vector(spec,ref,ref)
        score=abs(v.corr(labels.iloc[:split])) if v.nunique()>1 else 0.0
        score=float(score) if np.isfinite(score) else 0.0
        if spec[0] not in ranked or score>ranked[spec[0]][0]: ranked[spec[0]]=(score,spec)
    if set(ranked)!=set(OPERATORS): raise RuntimeError("operator registry incomplete")
    a,b=train.copy(),current.copy()
    # Fixed chronological blocks; no statistics learned from future/current data.
    block=max(1,split//8)
    used=0
    for i,op in enumerate(OPERATORS):
        spec=ranked[op][1]
        col="v3_op_%02d"%i
        parts=[]
        for start in range(0,len(train),block):
            chunk=train.iloc[start:start+block]
            reference=train.iloc[:start]
            parts.append(vector(spec,reference,chunk))
        values=pd.concat(parts).reindex(train.index)
        if not values.notna().any(): raise RuntimeError("no finite witness: "+op)
        a[col]=values
        b[col]=vector(spec,train,current)
        used+=1
    # Deduplicate optional second-stage interactions, preserving each mandatory
    # operator witness for auditability even where two witnesses coincide.
    signatures={pd.util.hash_pandas_object(a[k],index=False).values.tobytes() for k in a if k not in categories}
    extras=0
    for i in range(0,22,2):
        left,right="v3_op_%02d"%i,"v3_op_%02d"%(i+1)
        v=(a[left]*a[right]).replace([np.inf,-np.inf],np.nan)
        sig=pd.util.hash_pandas_object(v,index=False).values.tobytes()
        if sig in signatures or v.nunique()<2: continue
        signatures.add(sig)
        name="v3_interaction_%02d"%i
        a[name]=v
        b[name]=(b[left]*b[right]).replace([np.inf,-np.inf],np.nan)
        extras+=1
    return a,b,{"operator_witnesses_executed":used,"operator_families_in_model":used,"operator_candidates_enabled":len(ranked),"supported_operators":sorted(ranked),"second_stage_unique_interactions":extras,"candidate_features_screened":sum(1 for _ in candidates(train,categories))}
