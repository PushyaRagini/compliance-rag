"""Load documents and split them by legal section instead of by a fixed character count.

Two ideas matter here:
* Every chunk carries its title, citation and heading, so "within 30 days" is never
  separated from the rule it belongs to.
* We search small chunks but hand the generator the whole section ("small to big").
"""

import re
from pathlib import Path

from .guardrails import find_injection
from .models import LEVELS, Chunk

MAX_WORDS = 90
MAX_PARENT_WORDS = 600


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
    if not match:
        raise ValueError("document has no front matter")
    meta = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, match.group(2)


def _split_long(paragraph: str) -> list[str]:
    words = paragraph.split()
    if len(words) <= MAX_WORDS:
        return [paragraph]
    step = MAX_WORDS - 20  # 20 words of overlap
    return [" ".join(words[i : i + MAX_WORDS]) for i in range(0, max(1, len(words) - 20), step)]


def _pack(paragraphs: list[str]) -> list[str]:
    """Join short paragraphs until a chunk reaches MAX_WORDS."""
    chunks: list[str] = []
    for para in (piece for p in paragraphs for piece in _split_long(p)):
        if chunks and len((chunks[-1] + " " + para).split()) <= MAX_WORDS:
            chunks[-1] += "\n" + para
        else:
            chunks.append(para)
    return chunks


def _parent_window(section: str, chunk: str) -> str:
    """The whole section, or for very long sections a window that contains the chunk."""
    words = section.split()
    if len(words) <= MAX_PARENT_WORDS:
        return section
    target = chunk.split()
    start = next((i for i in range(len(words)) if words[i : i + len(target)] == target), 0)
    begin = max(0, start - (MAX_PARENT_WORDS - len(target)) // 2)
    return " ".join(words[begin : begin + MAX_PARENT_WORDS])


def chunk_document(raw: str) -> tuple[list[Chunk], list[str]]:
    """Return (chunks, quarantined section ids)."""
    meta, body = parse_front_matter(raw)
    level = meta.get("access_level", "")
    if level not in LEVELS:
        # Fail closed: a document with a missing or misspelled label is never loaded.
        raise ValueError(f"{meta.get('doc_id')}: unknown access_level {level!r}")
    chunks: list[Chunk] = []
    quarantined: list[str] = []
    for section in re.split(r"^## ", body, flags=re.M)[1:]:
        head, _, text = section.partition("\n")
        number, _, heading = (part.strip() for part in head.partition("|"))
        text = text.strip()
        section_id = f"{meta['doc_id']}#{number}"
        if not text:
            continue
        if find_injection(head + "\n" + text):
            quarantined.append(section_id)
            continue
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for i, piece in enumerate(_pack(paragraphs)):
            chunks.append(
                Chunk(
                    chunk_id=f"{section_id}/{i}",
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    framework=meta["framework"],
                    citation=f"{meta['cite_prefix']} {number}",
                    heading=heading,
                    text=piece,
                    parent_text=_parent_window(text, piece),
                    access_level=level,
                    source_url=meta.get("source_url", ""),
                )
            )
    return chunks, quarantined


def load_corpus(dirs: list[Path]) -> tuple[list[Chunk], list[str]]:
    chunks: list[Chunk] = []
    quarantined: list[str] = []
    for folder in dirs:
        if not folder.is_dir():
            raise FileNotFoundError(f"corpus folder not found: {folder}")
        for path in sorted(folder.glob("*.md")):
            good, bad = chunk_document(path.read_text(encoding="utf-8"))
            chunks += good
            quarantined += bad
    if not chunks:
        raise ValueError("no documents were loaded")
    return chunks, quarantined
