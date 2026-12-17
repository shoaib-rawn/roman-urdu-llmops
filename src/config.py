from pathlib import Path

# Paths: project root se, taake script kahin se bhi chale
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROMPTS_DIR = ROOT_DIR / "prompts"
EVAL_SET_PATH = DATA_DIR / "eval_set.csv"

# LLM settings
BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0
MAX_RETRIES = 5
REQUEST_DELAY_SECONDS = 2.0  # free tier ki rate limit se bachne ke liye

# Labels
LABELS = ("positive", "negative", "neutral")

# MLflow
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "roman-urdu-sentiment"
