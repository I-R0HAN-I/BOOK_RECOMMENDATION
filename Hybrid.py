import numpy as np
from CF import cf_recommend
from CB import content_recommend

def hybrid_recommend(book_name, top_n=10):
    cf_results = dict(cf_recommend(book_name, top_n * 3, verbose=False))
    cb_results = dict(content_recommend(book_name, top_n * 3, verbose=False))

    all_titles = list(set(cf_results) | set(cb_results))  

    cf_scores = [cf_results.get(t, 0) for t in all_titles]
    cb_scores = [cb_results.get(t, 0) for t in all_titles]

    cf_norm = normalize(cf_scores)
    cb_norm = normalize(cb_scores)

    combined = []
    for i, title in enumerate(all_titles):
        cf_s = cf_norm[i]
        cb_s = cb_norm[i]
        score = 0.7 * cf_s + 0.3 * cb_s # Hybrid Formula

        combined.append((title, float(score), float(cf_s), float(cb_s)))

    combined.sort(key=lambda x: x[1], reverse=True)
    final = combined[:top_n]

    print(f"\n{'='*60}\nHybrid Recommendations for '{book_name}'\n{'='*60}")

    for i, (title, score, cf_s, cb_s) in enumerate(final, 1):
        print(f"{i}. {title}")
        print(f"   combined: {score:.3f} | cf: {cf_s:.3f} | cb: {cb_s:.3f}\n")

    return final


def normalize(scores):
    if not scores:
        return []
    mn, mx = min(scores), max(scores)
    if mn == mx:
        return [0.5] * len(scores)
    return [(s - mn) / (mx - mn) for s in scores]


if __name__ == "__main__":
    hybrid_recommend(input("Enter a book: "))