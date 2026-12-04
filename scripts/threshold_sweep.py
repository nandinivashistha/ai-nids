import json
from pathlib import Path

import numpy as np
import pandas as pd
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

rows = []
for name, labels in families.items():
    held = df[df.Label.isin(labels)]
    known = df[(df.y == 1) & ~df.Label.isin(labels)]
    train = pd.concat([benign_train, known])

    model = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                          tree_method="hist", n_jobs=-1, eval_metric="logloss")
    model.fit(train[feats], train["y"])

    p_benign = model.predict_proba(benign_test[feats])[:, 1]
    p_held = model.predict_proba(held[feats])[:, 1]

    for target_fpr in [0.001, 0.005, 0.01, 0.02, 0.05]:
        thr = np.quantile(p_benign, 1 - target_fpr)
        rows.append(dict(held_out=name, target_fpr=target_fpr,
                         threshold=round(float(thr), 4),
                         detection_rate=round(float((p_held > thr).mean()), 4)))

out = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
out.to_csv("results/tables/threshold_sweep.csv", index=False)
print(out.pivot(index="held_out", columns="target_fpr", values="detection_rate").to_string())