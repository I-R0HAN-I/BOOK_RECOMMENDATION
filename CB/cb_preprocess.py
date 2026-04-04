import ast
import pandas as pd

df = pd.read_csv("data/books_1.Best_Books_Ever.csv", on_bad_lines="skip")
print(f"Raw loaded: {len(df)} books")

# English only
df = df[df["language"].fillna("English").str.contains("English", case=False, na=True)]

# drop if both description and genres missing
df = df.dropna(subset=["description", "genres"], how="all")

# fill nulls
df["description"] = df["description"].fillna("")
df["genres"]      = df["genres"].fillna("[]")
df["author"]      = df["author"].fillna("")
df["isbn"]        = df["isbn"].fillna("")


def parse_genres(g):
    try:
        items = ast.literal_eval(g)
        return " ".join(items) if isinstance(items, list) else str(g)
    except:
        return str(g)

df["genre_str"] = df["genres"].apply(parse_genres)

# soup — isbn NOT included, it's metadata not content
df["soup"] = (
    df["author"]      + " " +
    df["genre_str"]   + " " +
    df["genre_str"]   + " " +
    df["genre_str"]   + " " +
    df["description"]
)

df["title_normalized"] = (
    df["title"]
    .str.lower()
    .str.replace(r"[^a-z0-9 ]", "", regex=True)
    .str.strip()
)

df = df.dropna(subset=["title_normalized"])
df = df[df["title_normalized"].str.strip() != ""]

# ── keep isbn + coverImg as display columns for UI ── #
df = df[["title", "title_normalized", "genre_str", "soup", "isbn"]]
df = df.drop_duplicates(subset="title_normalized").reset_index(drop=True)

df.to_csv("data/cb_data.csv", index=False)
print(f"Clean books: {len(df)} → saved to cb_data.csv")