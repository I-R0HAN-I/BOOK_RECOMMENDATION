import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

df = pd.read_csv("data/cb_data.csv")

tfidf = TfidfVectorizer(
    max_features=15000,
    stop_words="english",
    ngram_range=(1, 2)
)
matrix = tfidf.fit_transform(df["soup"])
print(f"TF-IDF matrix: {matrix.shape}")

knn = NearestNeighbors(metric="cosine", algorithm="brute")
knn.fit(matrix)
print("KNN trained")

# df now carries title, genre_str, isbn, coverImg — all available in UI
joblib.dump({
    "df":     df,
    "knn":    knn,
    "matrix": matrix
}, "models/cb_model.pkl")

print("Saved → cb_model.pkl")