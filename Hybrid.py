import re
import numpy as np
from CF import cf_recommend
from CB import content_recommend


def clean(t):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\(.*?\)", "", str(t)).lower()).strip()


def normalize(scores):
    mn, mx = min(scores), max(scores)
    return [0.5] * len(scores) if mn == mx else [(s-mn)/(mx-mn) for s in scores]


def hybrid_recommend(book_name, top_n=10):
    cf_map = {clean(t): (t, s) for t, s in cf_recommend(book_name, top_n*3, verbose=False)}
    cb_map = {clean(t): (t, s) for t, s in content_recommend(book_name, top_n*3, verbose=False)}

    keys      = list(set(cf_map) | set(cb_map))
    cf_norm   = normalize([cf_map[k][1] if k in cf_map else 0 for k in keys])
    cb_norm   = normalize([cb_map[k][1] if k in cb_map else 0 for k in keys])

    combined  = sorted([
        ((cf_map.get(k) or cb_map[k])[0], 0.7*cf+0.3*cb, cf, cb)
        for k, cf, cb in zip(keys, cf_norm, cb_norm)
    ], key=lambda x: x[1], reverse=True)[:top_n]

    print(f"\n{'='*60}\nHybrid Recommendations for '{book_name}'\n{'='*60}")
    for i, (title, score, cf_s, cb_s) in enumerate(combined, 1):
        print(f"{i}. {title}\n   combined: {score:.3f} | cf: {cf_s:.3f} | cb: {cb_s:.3f}\n")

    return combined


if __name__ == "__main__":
    hybrid_recommend(input("Enter a book: "))