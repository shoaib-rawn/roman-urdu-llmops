from pathlib import Path
import pandas as pd
from datasets import load_dataset

RAW_DIR = Path("data/raw")
REVIEW_DIR = Path("data/review")
RAW_DIR.mkdir(parents=True, exist_ok=True)
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_LABEL = 40
SEED = 42

# 1. Download
ds = load_dataset("community-datasets/roman_urdu", split="train")
label_names = ds.features["sentiment"].names  # ['Positive', 'Negative', 'Neutral']

df = ds.to_pandas()
df["label"] = df["sentiment"].map(lambda i: label_names[i].lower())
df = df.rename(columns={"sentence": "text"})[["text", "label"]]
df.to_csv(RAW_DIR / "roman_urdu_raw.csv", index=False)

print("Original rows:", len(df))
print(df["label"].value_counts(), "\n")

# 2. Clean
df["text"] = df["text"].astype(str).str.strip()
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)

word_count = df["text"].str.split().str.len()
df = df[(word_count >= 3) & (df["text"].str.len() <= 300)]

# Ek hi jumla do alag labels ke saath = confusing, hata do
labels_per_text = df.groupby("text")["label"].nunique()
conflicting = labels_per_text[labels_per_text > 1].index
df = df[~df["text"].isin(conflicting)]
df = df.drop_duplicates(subset="text")

print("Conflicting texts removed:", len(conflicting))
print("Clean rows:", len(df))
print(df["label"].value_counts(), "\n")

# Baqi saaf data: Day 5 ke few-shot examples yahin se lenge
df.to_csv(RAW_DIR / "roman_urdu_clean.csv", index=False)

# 3. Har label se 80 candidates, human review ke liye
candidates = df.groupby("label", group_keys=False).sample(
    n=SAMPLES_PER_LABEL, random_state=SEED
)
candidates = candidates.sample(frac=1, random_state=SEED).reset_index(drop=True)
candidates["review"] = ""
candidates.to_csv(
    REVIEW_DIR / "candidates_to_review.csv", index=False, encoding="utf-8-sig"
)

print(f"{len(candidates)} candidates saved to data/review/candidates_to_review.csv")
