# Week 3: Your Own IVF Index

## Goal
Make search faster by changing what you search. Instead of comparing the query with every abstract, group the abstracts into clusters and search only the clusters closest to the query. Then measure the trade-off between recall and speed.

## Study material (about 4 hours)

1. **k-means clustering:** the algorithm that finds the cluster centres. Read the "Algorithm" section.
   https://scikit-learn.org/stable/modules/clustering.html#k-means
2. **IVF (Inverted File Index):** the idea behind this week. Read the FAISS wiki page on IVF indexes. Check the link works before you start, because FAISS reorganises its wiki from time to time.
   https://github.com/facebookresearch/faiss/wiki
3. **Recall:** the main quality measure. Read the ANN-Benchmarks explanation of recall vs. queries per second.
   https://ann-benchmarks.com
4. **Pinecone Learn:** a readable introduction to vector indexes and the speed–accuracy trade-off.
   https://www.pinecone.io/learn/

### Key ideas
- **Cluster (k-means):** repeat two steps until the centres stop moving. (1) Assign each vector to its nearest centre. (2) Move each centre to the average of its vectors.
- **Inverted lists:** for each cluster, store the list of vectors it contains.
- **nprobe:** the number of clusters you search. Small nprobe is fast but may miss neighbours. Large nprobe is slow but accurate.
- **Recall@10:** the fraction of the true top-10 neighbours (from Week 2's ground truth) that your search returned. A recall of 1.0 means no neighbours were missed.
- **Sanity check:** if nprobe equals the number of clusters, IVF searches everything, so recall must be 1.0.

## Assignment

Use the Week 1 embeddings, and the Week 2 files `ground_truth_top10.npy` and `query_ids.npy`. Starter code is in `starter.py`.

1. **Build the clusters.** Run k-means on all 20,000 embeddings with k = 141 (about the square root of N). Use scikit-learn's `KMeans`, or write Lloyd's algorithm yourself. Report how long it took and the number of iterations.
2. **Build the inverted lists.** For each cluster, store the indices of its vectors.
3. **Implement `ivf_search(query, k=10, nprobe=8)`.** Steps: (a) compare the query with the cluster centres, (b) pick the `nprobe` closest centres, (c) compare the query only with vectors in those clusters, (d) return the top-k.
4. **Measure recall and speed.** For the 200 queries saved in Week 2, compute recall@10 against `ground_truth_top10.npy`. Do this for nprobe = 1, 2, 4, 8, 16 and 32. Record recall and average query time in milliseconds.
5. **Plot recall vs. query time.** Label each point with its nprobe value.
6. **Sanity check.** Run nprobe = 141. Confirm recall is 1.0. Explain any difference from 1.0.
7. **Write-up (one page).** Include:
   - A table with nprobe, recall@10 and query time.
   - Which nprobe you would choose for an app, and why.
   - One thing that surprised you, and why.

**Stretch goal (optional):** try k = 50 or k = 300 clusters. Does the best nprobe for a given recall change?

## Submit
Put your notebook, the plot, the table and the write-up in `submissions/<your-github-username>/week3/`. Name the notebook `week3_<yourname>.ipynb`.

## Deadline
[Week 3 due date]

## Midterm report
Your midterm report covers Weeks 1–3 and is due [midterm date]. Put it in `submissions/<your-github-username>/midterm/` as `midterm_<yourname>.pdf`. See the midterm brief in the group presentation.
