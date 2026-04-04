import requests
import joblib
import difflib
import re
import pandas as pd
from CB import content_recommend, match_title, df, knn, matrix
from CF import cf_recommend, match_book

cf_model = joblib.load("models/cf_model.pkl")
cb_model = joblib.load("models/cb_model.pkl")


def fetch_book_metadata(book_name):
    google_url = "https://www.googleapis.com/books/v1/volumes"
    params = {"q": book_name, "maxResults": 5}
    
    try:
        response = requests.get(google_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if not data.get("items"):
            return _fetch_openlibrary_fallback(book_name)
        
        book = data["items"][0]["volumeInfo"]
        
        categories = book.get("categories", [])[:10]
        genres = book.get("genres", [])[:5]
        all_genres = list(set(categories + genres))
        
        title = book.get("title", book_name)
        authors = book.get("authors", ["Unknown"])
        author = authors[0] if authors else "Unknown"
        
        return {
            "title": title,
            "author": author,
            "genres": all_genres,
            "published_date": book.get("publishedDate", ""),
            "google_id": data["items"][0].get("id", "")
        }
    except Exception as e:
        print(f"Google Books API Error: {e}")
        return _fetch_openlibrary_fallback(book_name)


def _fetch_openlibrary_fallback(book_name):
    search_url = "https://openlibrary.org/search.json"
    params = {"q": book_name, "limit": 5}
    
    try:
        response = requests.get(search_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if not data.get("docs"):
            return None
        
        book = data["docs"][0]
        
        subjects = book.get("subject", [])[:10]
        genres = book.get("genre", [])[:10]
        all_genres = list(set(subjects + genres))
        
        title = book.get("title", book_name)
        author = book.get("author_name", ["Unknown"])[0] if book.get("author_name") else "Unknown"
        
        return {
            "title": title,
            "author": author,
            "genres": all_genres,
            "first_publish_year": book.get("first_publish_year"),
            "openlib_key": book.get("key", "")
        }
    except Exception as e:
        print(f"OpenLibrary Fallback Error: {e}")
        return None


def find_similar_by_genres(api_genres, top_n=10):
    if not api_genres:
        return []
    
    genre_lower = [g.lower().strip() for g in api_genres]
    
    all_genres_in_db = set()
    for g_str in df["genre_str"].dropna():
        for g in g_str.split(", "):
            all_genres_in_db.add(g.lower().strip())
    
    matched_genres = []
    for api_g in genre_lower:
        for db_g in all_genres_in_db:
            if api_g in db_g or db_g in api_g:
                matched_genres.append(db_g)
            elif difflib.get_close_matches(api_g, [db_g], n=1, cutoff=0.8):
                matched_genres.append(db_g)
    matched_genres = list(set(matched_genres))
    
    if not matched_genres:
        for api_g in genre_lower:
            for db_g in all_genres_in_db:
                words = api_g.split()
                if any(w in db_g for w in words if len(w) > 4):
                    matched_genres.append(db_g)
        matched_genres = list(set(matched_genres))
    
    if not matched_genres:
        return []
    
    genre_scores = {}
    for idx in df.index:
        book_genres = df.loc[idx, "genre_str"]
        if pd.isna(book_genres):
            continue
        book_genre_list = [g.lower().strip() for g in book_genres.split(", ")]
        
        score = 0
        for mg in matched_genres:
            if mg in book_genre_list:
                score += 1
        
        if score > 0:
            score = score / len(matched_genres)
            title = df.loc[idx, "title"]
            genre_scores[title] = {
                "score": score,
                "genres": book_genres,
                "idx": idx
            }
    
    sorted_books = sorted(genre_scores.items(), key=lambda x: x[1]["score"], reverse=True)[:top_n]
    
    results = []
    for title, info in sorted_books:
        results.append((title, round(info["score"], 3), info["genres"]))
    
    return results


def api_recommend(book_name, top_n=10, verbose=True):
    cb_results = content_recommend(book_name, top_n, verbose=False)
    cf_results = cf_recommend(book_name, top_n, verbose=False)
    
    if cb_results or cf_results:
        return cb_results, cf_results, None
    
    if verbose:
        print(f"\n'{book_name}' not found in local dataset.")
        print("Fetching metadata from Open Library API...\n")
    
    metadata = fetch_book_metadata(book_name)
    
    if not metadata:
        if verbose:
            print("Could not fetch book metadata from API.")
        return [], [], None
    
    if verbose:
        print(f"Found: '{metadata['title']}' by {metadata['author']}")
        print(f"Genres: {metadata['genres'][:5]}")
        print("\nFinding similar books based on genres...\n")
    
    genre_results = find_similar_by_genres(metadata["genres"], top_n)
    
    if not genre_results:
        if verbose:
            print("No similar books found based on genres.")
        return [], [], None
    
    api_results = [(title, score) for title, score, _ in genre_results]
    
    if verbose:
        print(f"{'='*60}")
        print(f"API-Based Recommendations for '{book_name}'")
        print(f"(Matched genres from: {metadata['title']})")
        print(f"{'='*60}\n")
        for i, (title, score, genres) in enumerate(genre_results, 1):
            print(f"  {i}. {title}")
            print(f"      genres: {genres}  |  api_score: {score}")
    
    return [], [], api_results


def full_recommend(book_name, top_n=10, verbose=True):
    cb_results, cf_results, api_results = api_recommend(book_name, top_n, verbose=False)
    
    all_results = {}
    
    if cb_results:
        for title, score in cb_results:
            all_results.setdefault(title, {})["cb"] = score
    
    if cf_results:
        for title, score in cf_results:
            all_results.setdefault(title, {})["cf"] = score
    
    if api_results:
        for title, score in api_results:
            all_results.setdefault(title, {})["api"] = score
    
    if not all_results:
        if verbose:
            print("\nNo recommendations found for this book.")
        return []
    
    combined = []
    for title, scores in all_results.items():
        total = 0
        count = 0
        if "cb" in scores:
            total += scores["cb"]
            count += 1
        if "cf" in scores:
            total += scores["cf"]
            count += 1
        if "api" in scores:
            total += scores["api"]
            count += 1
        combined.append((title, round(total / count, 3) if count else 0))
    
    combined.sort(key=lambda x: x[1], reverse=True)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Full Recommendations for '{book_name}'")
        print(f"{'='*60}\n")
        for i, (title, score) in enumerate(combined, 1):
            sources = []
            if title in [t for t, _ in cb_results or []]:
                sources.append("CB")
            if title in [t for t, _ in cf_results or []]:
                sources.append("CF")
            if title in [t for t, _ in api_results or []]:
                sources.append("API")
            print(f"  {i}. {title} ({', '.join(sources)}) - score: {score}")
    
    return combined


if __name__ == "__main__":
    import pandas as pd
    book = input("Enter a book name: ")
    full_recommend(book)
