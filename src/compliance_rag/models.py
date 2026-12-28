"""Data shapes shared across the project."""

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

LEVELS = {"public": 0, "internal": 1, "restricted": 2}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    framework: str
    citation: str
    heading: str
    text: str  # the small piece that is searched
    parent_text: str  # the whole section, given to the generator
    access_level: str
    source_url: str = ""

    @property
    def search_text(self) -> str:
        """Text plus its context, so a chunk still makes sense on its own."""
        return f"{self.title}. {self.citation}. {self.heading}. {self.text}"


@dataclass(frozen=True)
class User:
    name: str
    role: str
    max_level: str
    frameworks: frozenset[str] = field(default_factory=frozenset)
    can_read_audit: bool = False


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Source(BaseModel):
    number: int
    citation: str
    title: str
    heading: str
    text: str
    url: str = ""


class Answer(BaseModel):
    request_id: str
    decision: Literal["answered", "refused", "blocked"]
    reason: str
    answer: str
    confidence: float
    sources: list[Source] = []
    redactions: list[str] = []
    generator: str = ""
