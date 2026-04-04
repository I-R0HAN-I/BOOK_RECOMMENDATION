# cf_train.py — replace joblib.dump with this

import joblib
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

df = joblib.load(r"models/cf_filtered.pkl")

pt = df.pivot_table(
    index="title",
    columns="user_id",
    values="rating"
).fillna(0)

print(f"Pivot table : {pt.shape}")

sparse_matrix = csr_matrix(pt.values)
print(f"Sparse matrix : {sparse_matrix.shape}")

knn = NearestNeighbors(metric="cosine", algorithm="brute")
knn.fit(sparse_matrix)
print("KNN trained")

# save sparse + title index only — NOT the dense pt
joblib.dump({
    "titles": pt.index.tolist(),   # just the list of titles
    "knn":    knn,
    "sparse": sparse_matrix        # compressed, tiny
}, r"models/cf_model.pkl")

print("Saved → cf_model.pkl")