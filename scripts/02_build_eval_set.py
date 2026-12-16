from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

REVIEW_FILE = Path("data/review/candidates_to_review.csv")
OUTPUT_FILE = Path("data/eval_set.csv")
LABELS = {"positive", "negative", "neutral"}
VALID = LABELS | {"ok", "drop"}
SEED = 42

df = pd.read_csv(REVIEW_FILE, encoding="utf-8-sig", keep_default_na=False)
df["review"] = df["review"].astype(str).str.strip().str.lower()

# Fail fast: har row review honi chahiye
missing = df[df["review"] == ""]
if len(missing) > 0:
    raise SystemExit(f"{len(missing)} rows ka review khaali hai. Pehle sab bharo.")

invalid = df[~df["review"].isin(VALID)]
if len(invalid) > 0:
    raise SystemExit(f"Ghalat values mili: {sorted(invalid['review'].unique())}")

def decide(row):
    if row["review"] == "ok":
        return row["label"]
    return row["review"]  # sahi kiya hua label, ya "drop"

df["final_label"] = df.apply(decide, axis=1)

dropped = (df["final_label"] == "drop").sum()
corrected = (df["review"].isin(LABELS) & (df["review"] != df["label"])).sum()
df = df[df["final_label"] != "drop"]

print(f"Dropped: {dropped} | Corrected: {corrected} | Kept: {len(df)}")
print(df["final_label"].value_counts(), "\n")

# Balance: har class ko sabse chhoti class ke barabar karo
smallest = df["final_label"].value_counts().min()
df = df.groupby("final_label", group_keys=False).sample(n=smallest, random_state=SEED)

# Dev (70%) / Test (30%), dono mein classes barabar
dev, test = train_test_split(
    df, test_size=0.3, stratify=df["final_label"], random_state=SEED
)

final = pd.concat([dev.assign(split="dev"), test.assign(split="test")])
final = final[["text", "final_label", "split"]].rename(columns={"final_label": "label"})
final.insert(0, "id", range(1, len(final) + 1))
final.to_csv(OUTPUT_FILE, index=False)

print(pd.crosstab(final["label"], final["split"]))
print(f"\nSaved {len(final)} rows to {OUTPUT_FILE}")
