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
    # Materialize feature matrix once instead of converting the entire prefix per call.
    matrix = x.to_numpy()
    def score(end, target):
        if set(y[:end]) != {0, 1}:
            raise ValueError("context requires both classes")
        p = np.asarray(predictor.predict(matrix[:end].copy(), y[:end],
                                        target.to_numpy(), task_type="Classification"))
        if p.shape != (maximum, 2) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("invalid binary probability output")
        return p[:, 1]
    start = min_anchors * maximum
    # Preserve the exact expanding context and target block.
    import sys
    import time
    total = (len(x) - start) // maximum + 1
    began = time.monotonic()
    values_list = []
    for i, end in enumerate(range(start, len(x), maximum), 1):
        print(f"LimiX historical inference {i}/{total} context_rows={end}", file=sys.stderr, flush=True)
        values_list.append(score(end, x.iloc[end:end+maximum]))
        print(f"LimiX completed {i}/{total} elapsed_seconds={time.monotonic()-began:.1f}", file=sys.stderr, flush=True)
    values = np.concatenate(values_list)
    print(f"LimiX current inference {total}/{total} context_rows={len(x)}", file=sys.stderr, flush=True)
    out = train.iloc[start:].copy()
    out["limix_probability"] = values
    future = current.copy()
    future["limix_probability"] = score(len(x), q)
    return out, y[start:], future
