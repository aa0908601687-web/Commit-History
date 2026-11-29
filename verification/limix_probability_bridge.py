"""Past-only LimiX probability feature adapter for pooled lottery features."""
import numpy as np
import pandas as pd

def add_probabilities(train, labels, current, maximum, predictor, min_anchors=5):
    """Keep whole draws together; exclude target labels from predictor context."""
    if len(train) != len(labels) or len(train) % maximum or len(current) != maximum:
        raise ValueError("invalid draw blocks")
    if min_anchors < 1 or len(train) <= min_anchors * maximum:
        raise ValueError("insufficient historical context")
    x = train.copy()
    q = current.copy()
    if list(x.columns) != list(q.columns):
        raise ValueError("feature schema mismatch")
    for col in x.columns:
        if not pd.api.types.is_numeric_dtype(x[col]):
            raise ValueError("provide numeric encoded features to LimiX")
    y = np.asarray(labels)
    if not set(y).issubset({0, 1}):
        raise ValueError("binary labels required")
    def score(end, target):
        if set(y[:end]) != {0, 1}:
            raise ValueError("context requires both classes")
        p = np.asarray(predictor.predict(x.iloc[:end].to_numpy(), y[:end],
                                        target.to_numpy(), task_type="Classification"))
        if p.shape != (maximum, 2) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("invalid binary probability output")
        return p[:, 1]
    start = min_anchors * maximum
    values = np.concatenate([score(end, x.iloc[end:end+maximum])
                             for end in range(start, len(x), maximum)])
    out = train.iloc[start:].copy()
    out["limix_probability"] = values
    future = current.copy()
    future["limix_probability"] = score(len(x), q)
    return out, y[start:], future
