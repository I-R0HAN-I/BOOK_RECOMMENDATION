import numpy as np
import joblib
from CF import cf_recommend
from CB import content_recommend

WEIGHT_CF, WEIGHT_CB = 0.7, 0.3


def hybrid_recommend(book_name, top_n=10, weight_cf=0.7, weight_cb=0.3):
    cf_results = cf_recommend(book_name, top_n * 3, verbose=False)
    cb_results = content_recommend(book_name, top_n * 3, verbose=False)

    if not cf_results and not cb_results:
        print("\nNo recommendations found.")
        return []

    all_titles = {t for t, _ in cf_results} | {t for t, _ in cb_results}
    scores = {title: {"cf": next((s for t, s in cf_results if t == title), 0),
                      "cb": next((s for t, s in cb_results if t == title), 0)}
              for title in all_titles}

    cf_norm = _normalize([s["cf"] for s in scores.values()])
    cb_norm = _normalize([s["cb"] for s in scores.values()])

    for i, (title, score_dict) in enumerate(scores.items()):
        score_dict["cf_norm"] = cf_norm[i]
        score_dict["cb_norm"] = cb_norm[i]
        score_dict["combined"] = 0.7* score_dict["cf_norm"] + 0.3 * score_dict["cb_norm"]

    final_scores = sorted(scores.items(), key=lambda x: x[1]["combined"], reverse=True)[:top_n]

    print(f"\n{'='*60}\nHybrid Recommendations for '{book_name}'\n{'='*60}")

    for i, (title, s) in enumerate(final_scores, 1):
        print(f"  {i}. {title}\n      combined: {s['combined']:.3f} | cf: {s['cf_norm']:.3f} | cb: {s['cb_norm']:.3f}\n")

    return [(t, s["combined"]) for t, s in final_scores]


def _normalize(scores):
    if not scores:
        return []
    arr = np.array(scores)
    mn, mx = arr.min(), arr.max()
    return ((arr - mn) / (mx - mn) if mx != mn else np.full_like(arr, 0.5)).tolist()


def save_weights(weight_cf, weight_cb):
    joblib.dump({"cf": weight_cf, "cb": weight_cb}, "models/hybrid_weights.pkl")
    print(f"Weights saved: cf={weight_cf}, cb={weight_cb}")


def load_weights():
    try:
        data = joblib.load("models/hybrid_weights.pkl")
        return data.get("cf", WEIGHT_CF), data.get("cb", WEIGHT_CB)
    except FileNotFoundError:
        return WEIGHT_CF, WEIGHT_CB


if __name__ == "__main__":
    hybrid_recommend(input("Enter a book name: "))
