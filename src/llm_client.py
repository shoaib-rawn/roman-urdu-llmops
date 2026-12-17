import os
from dotenv import load_dotenv
from openai import OpenAI
from src import config


def get_client() -> OpenAI:
    load_dotenv(config.ROOT_DIR / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY nahi mili. .env file check karo.")
    return OpenAI(
        api_key=api_key,
        base_url=config.BASE_URL,
        max_retries=config.MAX_RETRIES,
    )
