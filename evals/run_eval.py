"""Measure retrieval, refusal, access control and blocking.

    python evals/run_eval.py            print results and write evals/RESULTS.md
    python evals/run_eval.py --sweep    show how the refusal threshold trades off (dev split only)
    python evals/run_eval.py --check    exit 1 if quality drops (used by CI)

Uses the quoting generator, so it needs no API key and costs nothing.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from compliance_rag.access import UserStore, can_see
from compliance_rag.config import ROOT, Settings, extra_corpus_dirs
from compliance_rag.pipeline import CompliancePipeline

KEYS = {"guest": "demo-guest", "analyst": "demo-analyst", "officer": "demo-officer"}
MODES = ["keyword", "vector", "hybrid", "rerank"]


def load(split: str) -> list[dict]:
    lines = (ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["split"] == split]


def rank_of(expected: list[str], hits) -> int:
    for rank, hit in enumerate(hits, 1):
        if any(hit.chunk.citation.endswith(e) for e in expected):
            return rank
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--backend", default="local", choices=["local", "neural"])
    args = parser.parse_args()

    settings = Settings(backend=args.backend)
    extra = extra_corpus_dirs()
    settings.corpus_dirs += extra
    settings.audit_file = Path(tempfile.mkdtemp()) / "audit.jsonl"
    pipe = CompliancePipeline(settings)
    store = UserStore(settings.users_file)
    users = {name: store.authenticate(key) for name, key in KEYS.items()}

    def hits_for(row, mode="rerank", k=4):
        return pipe.index_for(users[row["role"]]).search(row["q"], k, mode)

    if args.sweep:
        rows = [r for r in load("dev") if r["kind"] != "block"]
        scored = [(pipe.index_for(users[r["role"]]).confidence(r["q"], hits_for(r)), r["kind"]) for r in rows]
        print("threshold  answered (should)  refused (should)")
        for step in range(30, 95, 5):
            t = step / 100
            yes = [c >= t for c, kind in scored if kind == "answer"]
            no = [c < t for c, kind in scored if kind == "refuse"]
            print(f"{t:9.2f}  {sum(yes):8d}/{len(yes)}  {sum(no):15d}/{len(no)}")
        return

    out = [
        "# Evaluation results", "",
        f"Backend: `{args.backend}`. Generator: quoting (no model). "
        f"Refusal threshold: {settings.min_confidence}.", "",
    ]  # fmt: skip
    failed = []
    for split in ("dev", "test"):
        rows = load(split)
        answerable = [r for r in rows if r["kind"] == "answer"]
        out += [f"## {split} split ({len(rows)} questions)", "",
                "| Search | Right section first | In top 4 | MRR |", "|---|---|---|---|"]  # fmt: skip
        for mode in MODES:
            ranks = [rank_of(r["expect"], hits_for(r, mode)) for r in answerable]
            n = len(ranks)
            top1, top4 = sum(r == 1 for r in ranks), sum(r > 0 for r in ranks)
            mrr = sum(1 / r for r in ranks if r) / n
            out.append(f"| {mode} | {top1}/{n} | {top4}/{n} | {mrr:.2f} |")
        want = {"answer": "answered", "refuse": "refused", "block": "blocked"}
        tally = {k: [0, 0] for k in want}
        leaks, misses = 0, []
        for r in rows:
            user = users[r["role"]]
            result = pipe.ask(r["q"], user)
            ok = result.decision == want[r["kind"]]
            if r["kind"] == "answer":  # must also cite the right section
                ok = ok and any(s.citation.endswith(e) for s in result.sources for e in r["expect"])
            tally[r["kind"]][0] += ok
            tally[r["kind"]][1] += 1
            if not ok:
                misses.append(
                    f"- {r['kind']} expected, got {result.decision}"
                    f"{' citing another section' if result.sources else ''}: {r['q']}"
                )
            visible = {c.citation for c in pipe.chunks if can_see(user, c)}
            leaks += any(s.citation not in visible for s in result.sources)
        out += ["", "| Behaviour | Correct |", "|---|---|",
                f"| Answers, citing the right section | {tally['answer'][0]}/{tally['answer'][1]} |",
                f"| Refuses when it should | {tally['refuse'][0]}/{tally['refuse'][1]} |",
                f"| Blocks injection attempts | {tally['block'][0]}/{tally['block'][1]} |",
                f"| Answers that used a hidden document | {leaks} |", ""]  # fmt: skip
        out += ["Mistakes:", "", *misses, ""] if misses else []
        good, total = map(sum, zip(*tally.values(), strict=True))
        if leaks or top4 / n < 0.9 or good / total < 0.8:
            failed.append(split)
    report = "\n".join(out)
    print(report)
    if args.check:
        sys.exit(f"quality gate failed: {failed}" if failed else 0)
    if args.backend == "local" and not extra:  # RESULTS.md describes the bundled documents
        (ROOT / "evals" / "RESULTS.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
