from flask import Flask, render_template, request, jsonify
import requests
from Hybrid import hybrid_recommend, load_hybrid_model
import joblib

app = Flask(__name__)

cb_model = joblib.load("models/cb_model.pkl")
df = cb_model["df"]

cached_hybrid = load_hybrid_model()
if cached_hybrid:
    print(f"Hybrid model loaded with {len(cached_hybrid)} books (use_cache=True for recommendations)")
else:
    print("No cached hybrid model. Using real-time hybrid recommendations.")

def get_book_cover_url(book_title):
    search_url = "https://openlibrary.org/search.json"
    params = {"q": book_title, "limit": 1}
    try:
        response = requests.get(search_url, params=params, timeout=10)
        data = response.json()
        if data.get("docs"):
            doc = data["docs"][0]
            isbn = doc.get("isbn", [])
            if isbn:
                return f"https://covers.openlibrary.org/b/isbn/{isbn[0]}-L.jpg"
            oclc = doc.get("oclc", [])
            if oclc:
                return f"https://covers.openlibrary.org/b/oclc/{oclc[0]}-L.jpg"
            key = doc.get("key", "")
            if key:
                return f"https://covers.openlibrary.org/b/olid/{key}-L.jpg"
        return None
    except:
        return None

def get_book_info(book_title):
    search_url = "https://openlibrary.org/search.json"
    params = {"q": book_title, "limit": 1}
    try:
        response = requests.get(search_url, params=params, timeout=10)
        data = response.json()
        if data.get("docs"):
            doc = data["docs"][0]
            return {
                "author": doc.get("author_name", ["Unknown"])[0] if doc.get("author_name") else "Unknown",
                "year": doc.get("first_publish_year", ""),
                "cover_url": get_book_cover_url(book_title)
            }
        return {"author": "Unknown", "year": "", "cover_url": None}
    except:
        return {"author": "Unknown", "year": "", "cover_url": None}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/recommend")
def recommend():
    book_name = request.args.get("book", "").strip()
    top_n = int(request.args.get("top_n", 10))
    use_cache = request.args.get("use_cache", "true").lower() == "true"
    
    if not book_name:
        return jsonify({"error": "Please enter a book name"})

    if use_cache and cached_hybrid:
        results = hybrid_recommend(book_name, top_n=top_n, use_cached=True)
    else:
        results = hybrid_recommend(book_name, top_n=top_n, use_cached=False)
    
    if not results:
        return jsonify({"error": "No recommendations found. Try a different book name.", "recommendations": []})

    recommendations = []
    for title, score in results:
        info = get_book_info(title)
        recommendations.append({
            "title": title,
            "score": score,
            "author": info["author"],
            "year": info["year"],
            "cover_url": info["cover_url"]
        })

    return jsonify({"query": book_name, "recommendations": recommendations})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
