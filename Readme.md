# Roman Urdu Review Sentiment — LLMOps Pipeline

Classifying Roman Urdu customer reviews (positive / negative / neutral) with LLMs,
and applying the full LLMOps lifecycle: evaluation, experiment tracking, tracing,
API serving, Docker, CI evaluation gates, deployment and monitoring.

## Tech stack

Python · Groq (OpenAI-compatible API) · MLflow · FastAPI · Next.js · Docker · GitHub Actions

## Dataset

Source: Roman Urdu Data Set (Sharf, 2018), UCI Machine Learning Repository,
via Hugging Face `community-datasets/roman_urdu` (~20k sentences from e-commerce
reviews, Facebook and Twitter).

Evaluation set: 240 candidates (80 per class) were manually reviewed against
written guidelines (`data/review/GUIDELINES.md`). X labels were corrected and
Y rows dropped. The result was balanced and split into dev (70%) and test (30%).
Raw data is not committed; run `scripts/01_prepare_data.py` to download it.

## Setup

1. `py -3.11 -m venv .venv` and activate it
2. `python -m pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your API key
4. `python experiments/check_setup.py`

## Run an evaluation

```
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
python -m experiments.run_eval --limit 3   # smoke test
python -m experiments.run_eval             # full dev set, all prompts
```

Each run logs the model, prompt hash, data hash, metrics and per-row predictions to MLflow.

## Status

Work in progress — Day 1 of 15
