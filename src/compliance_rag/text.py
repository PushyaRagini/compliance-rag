"""Tokenizing helpers shared by keyword search, reranking and confidence scoring."""

import re

# Rule numbers such as 240.17a-4, 8-K, 164.404 and 4.5 stay whole; other words split normally.
_TOKEN = re.compile(r"\d[\w.]*-\w{1,2}\b|\d+(?:\.\d+)+\w*|[a-z0-9]+")

STOPWORDS = set(
    """a an the and or of to in on for by with from as at is are was were be been being do does did
    has have had it its this that these those there their they them we our us you your i my me he she
    what which who whom whose when where why how can could may might must shall should will would
    if then than so not no any all each other some such about into under over within after before
    much many long tell say says need needs give get make kind types type rule rules regulation
    regulations please explain describe mean means require required requires requirement
    requirements soon fast quickly count counts toward towards apply applies get gets own""".split()
)

# Small glossary: words people use -> words the rules use. Applied to questions only.
GLOSSARY = {
    "phi": ["health", "information"],
    "ephi": ["electronic", "phi"],
    "patient": ["individual"],
    "patients": ["individual"],
    "hhs": ["secretary"],
    "press": ["media"],
    "vendor": ["associate", "provider"],
    "vendors": ["associate", "provider"],
    "store": ["retained", "preserve", "keep"],
    "keep": ["retained", "preserve"],
    "kept": ["retained", "preserve"],
    "retain": ["preserve"],
    "hack": ["breach", "incident"],
    "breach": ["incident"],
    "deadline": ["days", "hours"],
    "anonymize": ["de-identified", "identified"],
    "deidentify": ["identified"],
    "charge": ["fee"],
    "cost": ["fee"],
    "money": ["fee"],
    "report": ["notify", "file"],
    "reported": ["notify", "file"],
    "tell": ["notify"],
    "lcr": ["liquidity", "coverage"],
    "hqla": ["liquid", "asset"],
    "slr": ["supplementary", "leverage"],
    "cet1": ["common", "equity"],
    "immutable": ["non-erasable", "erasable"],
    "delete": ["dispose", "disposal", "deletion"],
    "encrypt": ["encryption"],
    "staff": ["workforce"],
    "employees": ["workforce", "employee"],
    "hospital": ["entity"],
    "clinic": ["entity"],
    "letter": ["notice"],
    "bank": ["institution"],
    "banks": ["institution"],
    "bond": ["debt", "securities"],
    "bonds": ["debt", "securities"],
}


def stem(word: str) -> str:
    """Very small suffix stripper. Enough to match 'notify' with 'notification'."""
    if word[0].isdigit() or len(word) < 5:
        return word
    for suffix, repl in (
        ("ifications", "ify"), ("ification", "ify"), ("ified", "ify"), ("ifies", "ify"),
        ("ations", ""), ("ation", ""), ("ments", ""), ("ment", ""), ("ing", ""), ("ies", "y"),
        ("ied", "y"), ("ed", ""), ("es", ""), ("s", ""),
    ):  # fmt: skip
        if word.endswith(suffix) and len(word) - len(suffix) + len(repl) >= 4:
            word = word[: len(word) - len(suffix)] + repl
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def raw_tokens(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        out.append(tok)
        if "." in tok and "-" in tok:  # 240.17a-4 is also searchable as 17a-4
            out.append(tok.split(".", 1)[1])
    return out


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]


def query_concepts(query: str) -> list[set[str]]:
    """Each question word becomes a set: the word itself plus its glossary alternatives."""
    concepts = []
    for tok in dict.fromkeys(raw_tokens(query)):
        options = {stem(tok)} if tok not in STOPWORDS else set()
        for alt in GLOSSARY.get(tok, []):
            options.update(tokenize(alt))
        if options and options not in concepts:
            concepts.append(options)
    return concepts


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<!U\.S\.)(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return [p.strip() for p in parts if p.strip()]
