import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

df = pd.read_parquet("data/interim/cicids2017.parquet")
feats = [c for c in json.loads(Path("configs/feature_columns.json").read_text())
         if c in df.columns]
df["y"] = (df["Label"] != "BENIGN").astype(int)

families = {
    "DoS/DDoS": ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "DDoS"],
    "PortScan": ["PortScan"],
    "Brute force": ["FTP-Patator", "SSH-Patator"],
    "Web attacks": ["Web Attack - Brute Force", "Web Attack - XSS", "Web Attack - Sql Injection"],
    "Bot": ["Bot"],
}

benign = df[df.y == 0]
cut = benign.groupby("day")["Timestamp"].transform(lambda s: s.quantile(0.7))
benign_train = benign[benign.Timestamp < cut - pd.Timedelta("5min")]
benign_test = benign[benign.Timestamp >= cut]

# Isolation Forest sees benign traffic only
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
iso.fit(benign_train[feats].sample(300_000, random_state=42))
df["iso"] = -iso.score_samples(df[feats])          # higher = more anomalous
benign_train = df.loc[benign_train.index]
benign_test = df.loc[benign_test.index]

# threshold from benign TRAIN data (1% of normal flows flagged)
thr = np.quantile(df.loc[benign_train.index, "iso"], 0.99)

rows = []
for name, labels in families.items():
    held = df[df.Label.isin(labels)]
    known = df[(df.y == 1) & ~df.Label.isin(labels)]
    train = pd.concat([benign_train, known])
    test = pd.concat([benign_test, held])

    model = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                          tree_method="hist", n_jobs=-1, eval_metric="logloss")
    model.fit(train[feats], train["y"])
    proba = model.predict_proba(test[feats])[:, 1]

    rows.append(dict(
        held_out=name,
        n_attack=len(held),
        auc_xgboost=round(float(roc_auc_score(test["y"], proba)), 4),
        auc_isoforest=round(float(roc_auc_score(test["y"], test["iso"])), 4),
        iso_detect_rate=round(float((held["iso"] > thr).mean()), 4),
        iso_fpr=round(float((benign_test["iso"] > thr).mean()), 5),
    ))
    print(rows[-1])

out = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
out.to_csv("results/tables/anomaly_vs_supervised.csv", index=False)
print("\n", out.to_string(index=False))