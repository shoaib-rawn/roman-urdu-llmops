import re
import time
import mlflow
from openai import OpenAI
from src import config


def normalize(raw: str) -> str:
    """LLM ke jawab ko valid label banao, warna 'invalid'."""
    text = (raw or "").strip().lower()
    text = re.sub(r"[^a-z]", "", text)  # "Positive." -> "positive"
    return text if text in config.LABELS else "invalid"


@mlflow.trace
def classify(client: OpenAI, text: str, system_prompt: str) -> dict:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=config.MODEL,
        temperature=config.TEMPERATURE,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
    )
    latency = time.perf_counter() - start
    raw = response.choices[0].message.content

    return {
        "prediction": normalize(raw),
        "raw_output": raw,
        "latency": latency,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }
