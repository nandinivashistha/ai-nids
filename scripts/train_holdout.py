import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

df = pd.read_parquet("data/interim/cicids2017.parquet")
feats = [c for c in json.loads(Path("configs/feature_columns.json").read_text())
         if c in df.columns]
df["y"] = (df["Label"] != "BENIGN").astype(int)

# families to hold out one at a time
families = {
    "DoS/DDoS": ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "DDoS"],
    "PortScan": ["PortScan"],
    "Brute force": ["FTP-Patator", "SSH-Patator"],
    "Web attacks": ["Web Attack - Brute Force", "Web Attack - XSS", "Web Attack - Sql Injection"],
    "Bot": ["Bot"],
}

# benign is split by time (first 70% of each day = train, last 30% = test)
benign = df[df.y == 0]
cut = benign.groupby("day")["Timestamp"].transform(lambda s: s.quantile(0.7))
benign_train = benign[benign.Timestamp < cut - pd.Timedelta("5min")]
benign_test = benign[benign.Timestamp >= cut]

rows = []
for name, labels in families.items():
    held = df[df.Label.isin(labels)]
    known = df[(df.y == 1) & ~df.Label.isin(labels)]
    train = pd.concat([benign_train, known])
    test = pd.concat([benign_test, held])

    model = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                          tree_method="hist", n_jobs=-1, eval_metric="logloss")
    model.fit(train[feats], train["y"])
    pred = model.predict(test[feats])

    tn, fp, fn, tp = confusion_matrix(test["y"], pred, labels=[0, 1]).ravel()
    rows.append(dict(held_out=name, n_attack=len(held),
                     detection_rate=round(tp / (tp + fn), 4),
                     fpr=round(fp / (fp + tn), 5)))
    print(rows[-1])

out = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
out.to_csv("results/tables/leave_one_family_out.csv", index=False)
print("\n", out.to_string(index=False))