import os
import pickle
import numpy as np
import pandas as pd

experiments = {
    "Original MBRec on Beibei": "History_backup_beibei",
    "Original MBRec on Your Taobao Dataset": "History_backup_taobao_top5k",
    "Denoising + Behavior Weighting": "History_backup_improved_v2",
    "Stronger Behavior Weighting": "History_backup_tuned",
    "Stronger Weighting + Hyperparameter Tuning v1": "History_backup_tuned_hyper_v1",
    "Stronger Weighting + Hyperparameter Tuning v2": "History_backup_hyper_v2",
}

results = []

for exp_name, folder in experiments.items():

    his_files = [f for f in os.listdir(folder) if f.endswith(".his")]

    if len(his_files) == 0:
        print(f"No .his file found in {folder}")
        continue

    his_path = os.path.join(folder, his_files[0])

    with open(his_path, "rb") as f:
        his = pickle.load(f)

    hr = np.array(his["TestHR"], dtype=float)
    ndcg = np.array(his["TestNDCG"], dtype=float)

    best_hr = float(np.max(hr))
    best_ndcg = float(np.max(ndcg))

    best_hr_epoch = int(np.argmax(hr))
    best_ndcg_epoch = int(np.argmax(ndcg))

    final_hr = float(hr[-1])
    final_ndcg = float(ndcg[-1])

    results.append({
        "Experiment": exp_name,
        "History File": his_files[0],
        "Best HR@10": round(best_hr, 4),
        "Best HR Epoch": best_hr_epoch,
        "Best NDCG@10": round(best_ndcg, 4),
        "Best NDCG Epoch": best_ndcg_epoch,
        "Final HR@10": round(final_hr, 4),
        "Final NDCG@10": round(final_ndcg, 4),
    })

df = pd.DataFrame(results)

df = df.sort_values(
    by=["Best HR@10", "Best NDCG@10"],
    ascending=False
)

print(df.to_string(index=False))

df.to_csv("ALL_EXPERIMENTS_COMPARISON.csv", index=False)

print("\nSaved: ALL_EXPERIMENTS_COMPARISON.csv")