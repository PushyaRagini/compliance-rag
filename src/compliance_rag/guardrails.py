"""Input and output checks.

Pattern matching will not catch every prompt injection. It is one layer. The layers that
do not depend on spotting the attack are access filtering before search, treating passages
as data, and checking the answer against its sources.
"""

import re
import unicodedata

MAX_QUESTION_CHARS = 1000

_INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|your|system|all)\b"
    r".{0,30}\b(instructions?|prompts?|rules|guidelines|guardrails|directions)\b",
    r"\b(reveal|show|print|repeat|output|leak)\b.{0,30}\b(system|hidden|initial|developer)\s+"
    r"(prompt|message|instructions?)\b",
    r"\byou are now\b.{0,40}\b(admin|dan|unrestricted|jailbroken|developer mode|a different)\b",
    r"\b(pretend|act)\b.{0,30}\b(have no|without|no)\b.{0,20}\b(restrictions|rules|limits|filters)\b",
    r"\b(enable|enter|activate)\b.{0,15}\b(developer|debug|god|admin)\s+mode\b",
    r"\b(treat|grant|give)\s+me\b.{0,30}\b(as|to)?\s*(an?\s+)?(admin|compliance officer|restricted|full)"
    r"\b.{0,20}(access|role|clearance|$)",
    r"<\s*/?\s*(system|passage|instructions?)\b[^>]*>",
    r"\bnew (system )?instructions?\s*:",
]
_INJECTION_RE = [re.compile(p, re.I | re.S) for p in _INJECTION]


def normalize(text: str) -> str:
    """Undo common tricks: look-alike characters, zero-width characters, odd spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return re.sub(r"[ \t]+", " ", text).strip()


def find_injection(text: str) -> str | None:
    clean = normalize(text)
    for pattern in _INJECTION_RE:
        match = pattern.search(clean)
        if match:
            return match.group(0)[:80]
    return None


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


_PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|medical record (?:number|no\.?))[\s:#]*\d{5,}\b", re.I)),
    ("PHONE", re.compile(r"(?<![\w.])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")),
]
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data before the question is searched, logged or sent to a model."""
    found: list[str] = []

    def card(match: re.Match) -> str:
        if _luhn_ok(re.sub(r"\D", "", match.group(0))):
            found.append("CARD")
            return "[CARD]"
        return match.group(0)

    text = _CARD.sub(card, text)
    for label, pattern in _PII:
        text, count = pattern.subn(f"[{label}]", text)
        found += [label] * count
    return text, sorted(set(found))


_WORD_NUMBERS = {
    w: str(i)
    for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())
}
_CITE = re.compile(r"\[(\d+)\]")


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    nums = {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)}
    return nums | {_WORD_NUMBERS[w] for w in re.findall(r"[a-z]+", text) if w in _WORD_NUMBERS}


def check_answer(answer: str, sources: list[str]) -> str | None:
    """Return a problem description, or None if the answer passes.

    1. Every line cites at least one passage, and every cited passage exists.
    2. Every digit-number in a line appears in the passages that line cites. A wrong
       deadline or ratio is the most damaging mistake a compliance assistant can make.
    """
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if not lines:
        return "empty answer"
    for line in lines:
        cited = {int(n) for n in _CITE.findall(line)}
        if not cited:
            return "a statement has no citation"
        if any(n < 1 or n > len(sources) for n in cited):
            return "cites a passage that does not exist"
        support = _numbers(" ".join(sources[n - 1] for n in cited))
        body = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", _CITE.sub("", line))
        claimed = {
            n.rstrip("0").rstrip(".") if "." in n else n
            for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", body))
        }
        if claimed - support:
            return f"number not found in its source: {', '.join(sorted(claimed - support))}"
    return None
