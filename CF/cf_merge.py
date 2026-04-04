import pandas as pd

ratings = pd.read_csv("models/gb_ratings.csv")
books   = pd.read_csv("models/gb_books.csv")

print(f"Ratings : {ratings.shape}")
print(f"Books   : {books.shape}")

# keep only what we need from books
books = books[["book_id", "title", "authors", "isbn", "image_url"]]

# merge ratings with book metadata on book_id
df = pd.merge(ratings, books, on="book_id")
print(f"Merged  : {df.shape}")

df.to_csv("data/cf_combined.csv", index=False)
print("Saved → cf_combined.csv")
print(df.columns.tolist())
