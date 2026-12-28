"""Settings, read once from environment variables (and .env if present)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def extra_corpus_dirs() -> list[Path]:
    load_dotenv(ROOT / ".env")
    names = os.getenv("RAG_EXTRA_CORPUS", "").split(",")
    return [ROOT / name.strip() for name in names if name.strip()]


@dataclass
class Settings:
    corpus_dirs: list[Path] = field(default_factory=lambda: [ROOT / "data" / "corpus"])
    users_file: Path = ROOT / "config" / "users.demo.json"
    audit_file: Path = ROOT / "logs" / "audit.jsonl"
    audit_key: str = ""
    backend: str = "local"  # "local" or "neural"
    api_key: str = ""
    model: str = ""
    base_url: str = ""  # empty means OpenAI
    min_confidence: float = 0.42  # chosen on the dev split, see evals/
    top_k: int = 4  # passages given to the generator
    candidates: int = 20  # passages kept from each search before reranking

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        s = cls()
        s.backend = os.getenv("RAG_BACKEND") or s.backend
        s.api_key = os.getenv("LLM_API_KEY", "")
        s.model = os.getenv("LLM_MODEL", "")
        s.base_url = os.getenv("LLM_BASE_URL", "")
        s.min_confidence = float(os.getenv("RAG_MIN_CONFIDENCE") or s.min_confidence)
        s.audit_key = os.getenv("AUDIT_HMAC_KEY", "")
        s.corpus_dirs += extra_corpus_dirs()
        private_users = ROOT / "config" / "users.json"
        if private_users.exists():
            s.users_file = private_users
        return s
