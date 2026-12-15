# Week 2: Brute-Force Nearest-Neighbour Search

## Goal
Build the simplest possible search engine: compare the query with every abstract, then sort. Measure how the time grows as the dataset grows. This slow baseline is what Weeks 3–4 improve on.

## Study material (about 3 hours)

1. **NumPy broadcasting:** compute one query against thousands of vectors without a Python loop.
   https://numpy.org/doc/stable/user/basics.broadcasting.html
2. **`np.argpartition`:** find the top-k items faster than sorting everything.
   https://numpy.org/doc/stable/reference/generated/numpy.argpartition.html
3. **Timing code:** `time.perf_counter()` for accurate timings.
   https://docs.python.org/3/library/time.html#time.perf_counter
4. **Why exact search gets slow:** ANN-Benchmarks explains the speed vs. accuracy trade-off with real measurements.
   https://ann-benchmarks.com
5. **FAISS "Getting started":** shows the same brute-force search as a library call. Read it so you know what to expect in Week 4.
   https://github.com/facebookresearch/faiss/wiki/Getting-started

### Key ideas
- **Exact search** compares the query with all N vectors. The cost per query is roughly N × 384 multiplications, so doubling N roughly doubles the time.
- **Normalise once:** if every vector has length 1, cosine similarity is just a dot product.
- **Batching:** put all queries in a matrix and multiply once. This is much faster than a loop in Python.
- **Ground truth:** the exact top-k results are the "correct" answers. Every approximate method will be judged against them.

## Assignment

Use the same `arxiv_20k.csv` and embeddings from Week 1. Starter code is in `starter.py`.

1. **Implement `exact_search(db, query, k)`.** Return the indices and cosine scores of the top-k vectors. Use `argpartition` and then sort the top-k only.
2. **Check your work.** Compare your top-5 results with Week 1's `most_similar` on 5 queries. They must match.
3. **Implement a batch version** `exact_search_batch(db, queries, k)` that handles many queries at once. Confirm it returns the same results as the single-query version.
4. **Benchmark.** Use database sizes N = 2,000, 5,000, 10,000 and 20,000. For each size, time 100 random queries and report the average query time in milliseconds.
5. **Plot** query time against N. Explain in 3–5 sentences why the line has the shape it does.
6. **Save ground truth for Week 3.** Pick 200 query abstracts from the dataset. For the full 20,000-paper database, compute the exact top-10 indices for each query. Save them as `ground_truth_top10.npy` (shape 200 × 10) and save the query indices as `query_ids.npy`. You will need these in Week 3.
7. **Write-up (half a page).** Answer:
   - How did the time change as N grew? Is it linear?
   - Which part of your code is the bottleneck?

## Submit
Put your notebook, `ground_truth_top10.npy`, `query_ids.npy` and the write-up in `submissions/<your-github-username>/week2/`. Name the notebook `week2_<yourname>.ipynb`.

## Deadline
[Week 2 due date]
