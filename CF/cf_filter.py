import pandas as pd
import joblib

df = pd.read_csv("models/cf_combined.csv")
print(f"Combined      : {df.shape}")

# no zeros exist in goodbooks but drop just in case
df = df[df["rating"] > 0]

# users with >= 15 ratings
active_users  = df.groupby("user_id")["rating"].count()
df = df[df["user_id"].isin(active_users[active_users >= 15].index)]
print(f"After user filter  (>=15 ratings) : {df.shape}")

# books with >= 50 ratings from those users
popular_books = df.groupby("title")["rating"].count()
df = df[df["title"].isin(popular_books[popular_books >= 50].index)]
print(f"After book filter  (>=50 ratings) : {df.shape}")

print(f"Unique users : {df['user_id'].nunique()}")
print(f"Unique books : {df['title'].nunique()}")

joblib.dump(df, "models/cf_filtered.pkl")
print("Saved → cf_filtered.pkl")