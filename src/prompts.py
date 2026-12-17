import hashlib
from src import config


def list_prompts() -> list[str]:
    return sorted(p.stem for p in config.PROMPTS_DIR.glob("*.txt"))


def load_prompt(name: str) -> str:
    path = config.PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"Prompt nahi mila: {path}")
    return path.read_text(encoding="utf-8").strip()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
