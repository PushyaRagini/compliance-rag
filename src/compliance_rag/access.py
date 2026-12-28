"""Who the caller is, and which chunks they may see."""

import hashlib
import hmac
import json
from pathlib import Path

from .models import LEVELS, Chunk, User


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class UserStore:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self._users: list[tuple[str, User]] = []
        for entry in data["users"]:
            role = data["roles"][entry["role"]]
            if role["max_level"] not in LEVELS:
                raise ValueError(f"unknown level in role {entry['role']}")
            digest = entry.get("key_sha256") or hash_key(entry["key"])
            user = User(
                name=entry["name"],
                role=entry["role"],
                max_level=role["max_level"],
                frameworks=frozenset(role["frameworks"]),
                can_read_audit=bool(role.get("can_read_audit", False)),
            )
            self._users.append((digest, user))

    def authenticate(self, key: str) -> User | None:
        digest = hash_key(key)
        found = None
        for stored, user in self._users:  # constant-time compare, no early exit
            if hmac.compare_digest(stored, digest):
                found = user
        return found


def can_see(user: User, chunk: Chunk) -> bool:
    return LEVELS[chunk.access_level] <= LEVELS[user.max_level] and chunk.framework in user.frameworks


def visible_chunks(user: User, chunks: list[Chunk]) -> list[Chunk]:
    """Used BEFORE indexing, so hidden text cannot affect ranking, scores or the model."""
    return [c for c in chunks if can_see(user, c)]
