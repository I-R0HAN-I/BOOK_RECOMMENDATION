import joblib
import numpy as np
import difflib
import re

cf     = joblib.load(r"D:\LAST_TIME\cf_model.pkl")
titles = cf["titles"]       # plain list now
knn    = cf["knn"]
sparse = cf["sparse"]


def clean_title(t):
    t = re.sub(r"\(.*?\)", "", str(t))
    t = re.sub(r"[^a-z0-9 ]", "", t.lower())
    return t.strip()


def match_book(name):
    q           = clean_title(name)
    titles_clean = [clean_title(t) for t in titles if isinstance(t, str)]
    m = difflib.get_close_matches(q, titles_clean, n=1, cutoff=0.6)
    if not m:
        return None
    return titles[titles_clean.index(m[0])]


def cf_recommend(book_name, top_n=10, verbose=True):
    matched = match_book(book_name)

    if not matched:
        if verbose: print(f"'{book_name}' not found in CF dataset")
        return []

    idx = titles.index(matched)
    distances, indices = knn.kneighbors(
        sparse[idx], n_neighbors=top_n + 1
    )

    if verbose:
        print(f"\nCF recs for '{matched}':\n")

    results = []
    for i in range(1, len(indices[0])):
        title = titles[indices[0][i]]
        score = round(1 - distances[0][i], 4)
        if verbose:
            print(f"  {i}. {title}  (cf_score: {score})")
        results.append((title, score))

    return results


if __name__ == "__main__":
    cf_recommend(input("Enter a book name: "))