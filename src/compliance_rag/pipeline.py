"""The whole request, in order. Read this file first."""

import logging
import threading
import time
import uuid

from .access import visible_chunks
from .audit import AuditLog
from .chunking import load_corpus
from .config import Settings
from .generator import NO_ANSWER, ModelGenerator, QuoteGenerator
from .guardrails import MAX_QUESTION_CHARS, check_answer, find_injection, normalize, redact_pii
from .models import Answer, Source, User
from .retrieval import Retriever

log = logging.getLogger(__name__)

# The same words whether the answer does not exist or the user may not see it,
# so a refusal never reveals that a hidden document exists.
REFUSAL = (
    "I could not find enough support for an answer in the documents available to you. "
    "Try naming the rule or section, or ask your compliance team."
)
BLOCKED = "This request was blocked because it looks like an attempt to change how I work."


class CompliancePipeline:
    def __init__(self, settings: Settings, generator=None):
        self.settings = settings
        self.chunks, self.quarantined = load_corpus(settings.corpus_dirs)
        for section in self.quarantined:
            log.warning("quarantined at load (possible prompt injection): %s", section)
        if generator is None and settings.api_key:
            generator = ModelGenerator(settings.api_key, settings.model, settings.base_url)
        self.generator = generator  # None means: quote the passages
        self._indexes: dict[tuple, Retriever | None] = {}
        self._lock = threading.Lock()
        self.audit = AuditLog(settings.audit_file, settings.audit_key)

    def index_for(self, user: User) -> Retriever | None:
        """One index per access scope, holding only what that scope may see.

        Filtering a shared index would be cheaper, but its word weights would still depend on
        hidden documents, and the confidence score could then hint at what they contain.
        """
        scope = (user.max_level, user.frameworks)
        with self._lock:
            if scope not in self._indexes:
                chunks = visible_chunks(user, self.chunks)
                self._indexes[scope] = (
                    Retriever(chunks, self.settings.backend, self.settings.candidates) if chunks else None
                )
            return self._indexes[scope]

    def ask(self, question: str, user: User) -> Answer:
        started = time.perf_counter()
        # 1. Clean the question and strip personal data. The original is not kept.
        question, redactions = redact_pii(normalize(question))
        result = self._answer(question, user)
        result.redactions = redactions
        # 8. Log it. If this raises, the caller gets an error and no answer (fail closed).
        self.audit.append(
            request_id=result.request_id,
            user=user.name,
            role=user.role,
            question=question[:MAX_QUESTION_CHARS],
            decision=result.decision,
            reason=result.reason,
            confidence=result.confidence,
            sources=[s.citation for s in result.sources],
            redactions=redactions,
            generator=result.generator,
            ms=round((time.perf_counter() - started) * 1000),
        )
        return result

    def _answer(self, question: str, user: User) -> Answer:
        def stop(decision: str, reason: str, text: str, confidence: float = 0.0, gen: str = ""):
            return Answer(
                request_id=request_id, decision=decision, reason=reason, answer=text,
                confidence=round(confidence, 3), generator=gen,
            )  # fmt: skip

        request_id = uuid.uuid4().hex[:12]
        # 2. Input guardrails.
        if not question or len(question) > MAX_QUESTION_CHARS:
            return stop("blocked", "bad_length", f"Ask in 1 to {MAX_QUESTION_CHARS} characters.")
        if find_injection(question):
            return stop("blocked", "prompt_injection", BLOCKED)

        # 3. Access control: an index that contains only what this user may see.
        index = self.index_for(user)
        if index is None:
            return stop("refused", "low_confidence", REFUSAL)

        # 4. Hybrid search and reranking.
        hits = index.search(question, self.settings.top_k)

        # 5. Refuse when the evidence is weak, before any model is called.
        confidence = index.confidence(question, hits)
        if confidence < self.settings.min_confidence:
            return stop("refused", "low_confidence", REFUSAL, confidence)

        # 6. Generate from the passages only.
        sources = [
            Source(
                number=n, citation=h.chunk.citation, title=h.chunk.title,
                heading=h.chunk.heading, text=h.chunk.parent_text, url=h.chunk.source_url,
            )
            for n, h in enumerate(hits, 1)
        ]  # fmt: skip
        quote = QuoteGenerator(index.bm25)
        gen, reason = self.generator or quote, "ok"
        try:
            text = gen.generate(question, sources)
        except Exception as exc:  # network trouble, bad key, rate limit
            log.warning("generator failed (%s), quoting instead", type(exc).__name__)
            gen, reason = quote, "model_error_quoted_instead"
            text = gen.generate(question, sources)
        if NO_ANSWER in text:
            return stop("refused", "model_found_no_answer", REFUSAL, confidence, gen.name)

        # 7. Output guardrail: citations and numbers must match the passages.
        evidence = [f"{s.citation} {s.heading} {s.text}" for s in sources]
        problem = check_answer(text, evidence)
        if problem and gen is not quote:
            log.warning("answer rejected (%s), quoting instead", problem)
            gen, reason = quote, "failed_grounding_quoted_instead"
            text = gen.generate(question, sources)
            problem = check_answer(text, evidence)
        if problem:
            return stop("refused", "failed_grounding", REFUSAL, confidence, gen.name)
        return Answer(
            request_id=request_id, decision="answered", reason=reason, answer=text,
            confidence=round(confidence, 3), generator=gen.name,
            sources=[s for s in sources if f"[{s.number}]" in text],
        )  # fmt: skip
