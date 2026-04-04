import joblib
import difflib

cb     = joblib.load("models/cb_model.pkl")
df     = cb["df"]
knn    = cb["knn"]
matrix = cb["matrix"]


def match_title(name):
    q = name.lower().strip()
    # filter out any NaN or non-string values before matching
    titles = [t for t in df["title_normalized"].tolist() if isinstance(t, str)]
    m = difflib.get_close_matches(q, titles, n=1, cutoff=0.6)
    return m[0] if m else None


def content_recommend(book_name, top_n=10, verbose=True):
    matched = match_title(book_name)

    if not matched:
        if verbose:
            print(f"'{book_name}' not found in dataset")
        return []

    idx = df[df["title_normalized"] == matched].index[0]

    distances, indices = knn.kneighbors(
        matrix[idx], n_neighbors=top_n + 1
    )

    if verbose:
        matched_title = df.loc[idx, "title"]
        matched_genre = df.loc[idx, "genre_str"]
        print(f"\nRecs for '{matched_title}'")
        print(f"Genres: {matched_genre}\n")

    results = []
    
    for i in range(1, len(indices[0])):
        title = df.loc[indices[0][i], "title"]
        genre = df.loc[indices[0][i], "genre_str"]
        score = round(1 - distances[0][i], 3)
        if verbose:
            print(f"  {i}. {title}")
            print(f"      genres: {genre}  |  cb_score: {score}")
        results.append((title, score))

    return results


if __name__ == "__main__":
    content_recommend(input("Enter a book name: "))
