"""Download the official text of the rules from the public eCFR API into data/ecfr/.

    python scripts/fetch_ecfr.py
Then set RAG_EXTRA_CORPUS=data/ecfr in .env and restart.
"""

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "https://www.ecfr.gov/api/versioner/v1"
OUT = Path(__file__).resolve().parents[1] / "data" / "ecfr"
# (file name, framework, CFR title, part, only these sections or None for the whole part)
PARTS = [
    ("ecfr-hipaa", "HIPAA", 45, 164, None),
    ("ecfr-basel-capital", "BASEL", 12, 217, {"217.10", "217.11", "217.20", "217.22"}),
    ("ecfr-basel-liquidity", "BASEL", 12, 249, None),
    ("ecfr-sec-17a", "SEC", 17, 240, {"240.17a-3", "240.17a-4"}),
    ("ecfr-sec-reg-sp", "SEC", 17, 248, {"248.30"}),
]


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "compliance-rag-demo"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def to_markdown(xml: bytes, name: str, framework: str, title: int, part: int, only) -> str:
    lines = [
        "---", f"doc_id: {name}", f"title: {title} CFR Part {part} (official text)",
        f"framework: {framework}", f"cite_prefix: {title} CFR", "access_level: public",
        f"source_url: https://www.ecfr.gov/current/title-{title}/part-{part}", "---", "",
    ]  # fmt: skip
    for section in ET.fromstring(xml).iter("DIV8"):
        number = section.get("N", "").replace("§", "").strip()
        if only and number not in only:
            continue
        head = " ".join("".join(section.find("HEAD").itertext()).split())
        heading = re.sub(r"^§\s*\S+\s*", "", head).replace("|", "/")
        paragraphs = [" ".join("".join(p.itertext()).split()) for p in section.iter("P")]
        body = "\n\n".join(p for p in paragraphs if p)
        if body:
            lines += [f"## {number} | {heading}", body, ""]
    return "\n".join(lines)


def main() -> None:
    dates = {t["number"]: t["up_to_date_as_of"] for t in json.loads(get(f"{API}/titles.json"))["titles"]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, framework, title, part, only in PARTS:
        xml = get(f"{API}/full/{dates[title]}/title-{title}.xml?part={part}")
        text = to_markdown(xml, name, framework, title, part, only)
        (OUT / f"{name}.md").write_text(text, encoding="utf-8")
        print(f"{name}: {text.count(chr(10) + '## ')} sections, as of {dates[title]}")


if __name__ == "__main__":
    main()
