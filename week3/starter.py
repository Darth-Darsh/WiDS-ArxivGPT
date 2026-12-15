"""
Week 3 starter: an IVF (Inverted File) index built from scratch.

Fill in every function marked TODO. Run with:
    python week3/starter.py
"""
import numpy as np


def kmeans(x, k, iters=50, seed=0):
    """Lloyd's algorithm. Returns (centres, labels).

    x:      matrix of shape (N, d)
    centres: matrix of shape (k, d)
    labels:  array of length N, the cluster id of each row
    Steps per iteration:
      1. assign each row to its nearest centre
      2. move each centre to the mean of its rows
    Stop after `iters` iterations or when the labels stop changing.
    """
    # TODO: implement (or use sklearn.cluster.KMeans and return its centres and labels)
    raise NotImplementedError


def build_ivf(db, centres, labels):
    """Return a list with one entry per cluster: the array of row indices in that cluster."""
    # TODO: implement
    raise NotImplementedError


def ivf_search(db, centres, lists, query, k=10, nprobe=8):
    """Approximate top-k search.

    1. score the query against every centre and pick the nprobe closest
    2. compare the query only with the rows in those clusters
    3. return (indices, scores) of the best k, highest score first
    """
    # TODO: implement
    raise NotImplementedError


def recall_at_k(found, truth):
    """Average fraction of the true top-k that were found.

    found, truth: arrays of shape (Q, k) with row indices.
    """
    hits = [len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # Synthetic test: replace with your Week 1 embeddings and Week 2 ground truth.
    rng = np.random.default_rng(0)
    db = rng.normal(size=(2_000, 384)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    centres, labels = kmeans(db, k=45)
    lists = build_ivf(db, centres, labels)
    print("clusters:", len(lists), "largest:", max(len(l) for l in lists))
