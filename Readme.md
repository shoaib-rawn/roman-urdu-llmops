# Roman Urdu Review Sentiment — LLMOps Pipeline

Classifying Roman Urdu customer reviews (positive / negative / neutral) with LLMs,
and applying the full LLMOps lifecycle: evaluation, experiment tracking, tracing,
API serving, Docker, CI evaluation gates, deployment and monitoring.

## Tech stack

Python · Groq (OpenAI-compatible API) · MLflow · FastAPI · Next.js · Docker · GitHub Actions

## Setup

1. `py -3.11 -m venv .venv` and activate it
2. `python -m pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your API key
4. `python experiments/check_setup.py`

## Status

Work in progress — Day 1 of 15
