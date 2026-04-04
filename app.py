import streamlit as st
from Hybrid import hybrid_recommend

st.set_page_config(page_title="Book Recommender", layout="centered")

st.title("Hybrid Book Recommendation System")
st.caption("Content-Based + Collaborative Filtering")

book = st.text_input("Enter a book name", placeholder="e.g. The Hunger Games")

if st.button("Recommend") and book.strip():
    with st.spinner("Finding recommendations..."):
        results = hybrid_recommend(book.strip(), top_n=10)

    if results:
        st.subheader(f"Top recommendations for '{book}'")

        st.dataframe(
            data=[
                {
                    "Title":   title,
                    "Hybrid":  round(score, 3),
                    "CF":      round(cf, 3),
                    "CB":      round(cb, 3),
                }
                for title, score, cf, cb in results
            ],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Book not found. Try a different title.")