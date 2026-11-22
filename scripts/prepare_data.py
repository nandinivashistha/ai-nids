import json
from pathlib import Path

from nids.data.clean import clean, feature_columns
from nids.data.load import load_raw

df = clean(load_raw())

Path("data/interim").mkdir(parents=True, exist_ok=True)
df.to_parquet("data/interim/cicids2017.parquet", index=False)

feats = feature_columns(df)
Path("configs").mkdir(exist_ok=True)
Path("configs/feature_columns.json").write_text(json.dumps(feats, indent=2))

print(f"{len(df):,} rows, {len(feats)} features")
print(df["Label"].value_counts())