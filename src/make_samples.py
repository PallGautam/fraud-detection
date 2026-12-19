"""Save a few real transactions from the dataset for the demo."""
import json
from pathlib import Path

import pandas as pd

df = pd.read_csv("data/creditcard.csv").drop_duplicates()
fraud = df[df["Class"] == 1].sample(3, random_state=42)
legit = df[df["Class"] == 0].sample(3, random_state=42)

samples = []
for label, part in [("fraud", fraud), ("legit", legit)]:
    for _, row in part.iterrows():
        feats = {k: float(v) for k, v in row.drop("Class").items()}
        samples.append({"label": label, "features": feats})

Path("models").mkdir(exist_ok=True)
with open("models/samples.json", "w") as f:
    json.dump(samples, f)
print(f"Saved {len(samples)} samples to models/samples.json")
