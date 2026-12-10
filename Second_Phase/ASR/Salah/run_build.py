"""
run_build.py -- builds the ML rows (text / known / state / target) with the Run button.
Keep it in the same folder as rules_v1.py, edit the two paths below, then press Run.
"""
import pandas as pd

from rules import build_dataset

SRC = r"/First_Phase/Amr/no_lookup_dataset.parquet"  # diacritized verses
DST = r"D:\NLP Project\ml_rows.parquet"                                       # where the result is written

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)

df = pd.read_parquet(SRC)
print("shape:", df.shape)
print("columns:", df.columns.tolist())

if not {"shatr_1", "shatr_2"} <= set(df.columns):
    raise SystemExit("This file has no shatr_1 / shatr_2 columns. Send me the column list printed above.")

res = build_dataset(df, ("shatr_1", "shatr_2"), training=True)
res.to_parquet(DST, index=False)
print("written to", DST)
print(res.head(3).to_string())
