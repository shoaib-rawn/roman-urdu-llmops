import hashlib
import pandas as pd
from src import config


def load_eval_set(split: str = "dev") -> pd.DataFrame:
    df = pd.read_csv(config.EVAL_SET_PATH)
    df = df[df["split"] == split]
    if df.empty:
        raise SystemExit(f"'{split}' split mein koi row nahi mili.")
    return df.reset_index(drop=True)


def file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]
