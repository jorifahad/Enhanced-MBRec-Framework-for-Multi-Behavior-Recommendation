import os
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

# =========================
# Path
# =========================
csv_path = r"C:\Users\LENOVO\Desktop\proj\taobao_top200k_users_top5k_items.csv"
out_dir = "data/taobao"
os.makedirs(out_dir, exist_ok=True)

# =========================
# Read CSV
# =========================
df = pd.read_csv(csv_path)

if list(df.columns) != ["user_id", "item_id", "category_id", "behavior", "timestamp"]:
    df.columns = ["user_id", "item_id", "category_id", "behavior", "timestamp"]

print("Original shape:", df.shape)
print("Original behavior counts:")
print(df["behavior"].value_counts())

# =========================
# Keep MBRec behaviors
# =========================
behs = ["pv", "fav", "cart", "buy"]
df = df[df["behavior"].isin(behs)].copy()

df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

# =========================
# Leave-one-out split

buy_df = df[df["behavior"] == "buy"].copy()

last_buy_idx = buy_df.groupby("user_id")["timestamp"].idxmax()

test_df = df.loc[last_buy_idx].copy()
train_df = df.drop(index=last_buy_idx).copy()


train_buy_users = train_df[train_df["behavior"] == "buy"]["user_id"].unique()

train_df = train_df[train_df["user_id"].isin(train_buy_users)].copy()
test_df = test_df[test_df["user_id"].isin(train_buy_users)].copy()
df = df[df["user_id"].isin(train_buy_users)].copy()


all_users = sorted(test_df["user_id"].unique())
all_items = sorted(df["item_id"].unique())

user_map = {u: i for i, u in enumerate(all_users)}
item_map = {it: i for i, it in enumerate(all_items)}

num_users = len(user_map)
num_items = len(item_map)

print("\nAfter final filtering:")
print("Users:", num_users)
print("Items:", num_items)
print("Train interactions:", len(train_df))
print("Test users:", len(test_df))

print("\nTrain behavior counts:")
print(train_df["behavior"].value_counts())

print("\nTest behavior counts:")
print(test_df["behavior"].value_counts())

# =========================
# Save mappings
# =========================
pd.DataFrame({
    "original_user_id": list(user_map.keys()),
    "user_index": list(user_map.values())
}).to_csv(os.path.join(out_dir, "user_mapping.csv"), index=False)

pd.DataFrame({
    "original_item_id": list(item_map.keys()),
    "item_index": list(item_map.values())
}).to_csv(os.path.join(out_dir, "item_mapping.csv"), index=False)

# =========================
# Build train matrices
# =========================
for beh in behs:
    sub = train_df[train_df["behavior"] == beh].copy()

    rows = sub["user_id"].map(user_map)
    cols = sub["item_id"].map(item_map)

    valid = rows.notna() & cols.notna()
    rows = rows[valid].astype(int).values
    cols = cols[valid].astype(int).values

    data = np.ones(len(rows), dtype=np.float32)

    mat = csr_matrix((data, (rows, cols)), shape=(num_users, num_items))
    mat = (mat != 0).astype(np.float32)

    with open(os.path.join(out_dir, "trn_" + beh), "wb") as f:
        pickle.dump(mat, f)

    print(f"Saved trn_{beh}: {mat.shape}, nnz={mat.nnz}")

# =========================
# Build test interaction
# =========================
tst_int = np.array([None] * num_users, dtype=object)

for _, row in test_df.iterrows():
    u = user_map[row["user_id"]]
    it = item_map[row["item_id"]]
    tst_int[u] = it

with open(os.path.join(out_dir, "tst_int"), "wb") as f:
    pickle.dump(tst_int, f)

print("\nSaved tst_int:", len(tst_int))
print("DONE! Taobao files saved in data/taobao/")