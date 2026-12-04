import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from xgboost import XGBClassifier

from nids.data.split import random_split, temporal_split, class_coverage

df = pd.read_parquet("data/interim/cicids2017.parquet")
feats = [c for c in json.loads(Path("configs/feature_columns.json").read_text())
         if c in df.columns]
df["y"] = (df["Label"] != "BENIGN").astype(int)

Path("results/tables").mkdir(parents=True, exist_ok=True)


def run(name, train, test):
    print(f"\n=== {name} ===  train={len(train):,}  test={len(test):,}")
    print(class_coverage(train, test))

    model = XGBClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.1,
        tree_method="hist", n_jobs=-1, eval_metric="logloss",
    )
    model.fit(train[feats], train["y"])
    pred = model.predict(test[feats])

    p, r, f1, _ = precision_recall_fscore_support(
        test["y"], pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(test["y"], pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn)
    print(f"precision={p:.4f} recall={r:.4f} f1={f1:.4f} FPR={fpr:.5f}  (FP={fp}, FN={fn})")

    test = test.assign(pred=pred)
    per_class = (test[test.y == 1].groupby("Label")
                 .agg(n=("pred", "size"), detected=("pred", "sum")))
    per_class["detection_rate"] = (per_class.detected / per_class.n).round(4)
    print(per_class.sort_values("detection_rate"))

    per_class.to_csv(f"results/tables/per_class_{name}.csv")
    return dict(split=name, precision=p, recall=r, f1=f1, fpr=fpr, fp=fp, fn=fn)


rows = []
rows.append(run("random", *random_split(df)))
rows.append(run("temporal", *temporal_split(df)))

summary = pd.DataFrame(rows)
summary.to_csv("results/tables/split_comparison.csv", index=False)
print("\n", summary.round(5).to_string(index=False))