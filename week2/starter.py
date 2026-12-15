"""
Week 2 starter: brute-force nearest-neighbour search.

Fill in every function marked TODO. Run the timing demo with:
    python week2/starter.py
(Once your functions work, the timing demo will also run.)
"""
import time

import numpy as np


def normalise(x):
    """Scale each row to length 1. Accepts a single vector or a matrix."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / np.linalg.norm(x)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def exact_search(db, query, k=5):
    """Return (indices, scores) of the top-k most similar rows of db.

    db:    matrix of shape (N, 384), rows already normalised
    query: vector of shape (384,), normalised
    Steps:
      1. scores = db @ query               (one score per row)
      2. use np.argpartition to find the k largest scores
      3. sort those k by score, highest first
    """
    # TODO: implement
    raise NotImplementedError


def exact_search_batch(db, queries, k=5):
    """Same as exact_search, but for many queries at once.

    queries: matrix of shape (Q, 384). Returns indices and scores of shape (Q, k).
    Hint: scores = queries @ db.T gives a (Q, N) matrix.
    """
    # TODO: implement
    raise NotImplementedError


def time_search(db, queries, k=5):
    """Average query time in milliseconds for single-query search."""
    start = time.perf_counter()
    for q in queries:
        exact_search(db, q, k)
    elapsed = time.perf_counter() - start
    return 1000 * elapsed / len(queries)


if __name__ == "__main__":
    # Synthetic data so you can test your code before using the real embeddings.
    rng = np.random.default_rng(0)
    db = normalise(rng.normal(size=(20_000, 384)))
    queries = normalise(rng.normal(size=(100, 384)))
    for n in [2_000, 5_000, 10_000, 20_000]:
        print(f"N={n:>6}: {time_search(db[:n], queries):.3f} ms per query")
