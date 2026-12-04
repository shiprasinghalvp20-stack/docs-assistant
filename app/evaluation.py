"""Retrieval evaluation: Hit Rate@k, MRR and off-topic rejection on a labelled question set.

Retrieval only - no LLM calls, so it's free and fully repeatable.

Each question is searched ONCE per chunk setting (no threshold, top max_k results);
every MIN_SCORE value is then scored from those same results, so sweeping thresholds
costs nothing extra.

Run it:  python -m eval.run_eval
"""
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.embeddings import Embeddings

from app.services.ingestion import ingest_pdf
from app.services.vector_store import VectorStore

Category = Literal["answerable", "off_topic", "unanswerable"]


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    category: Category
    expected: frozenset[tuple[str, int]]   # {(file, page)}; empty for off_topic / unanswerable
    group: str = ""                        # which document it's about, e.g. "handbook" / "resume"
    evidence: tuple[str, ...] = ()         # a retrieved chunk containing one of these = right chunk


@dataclass
class QuestionRun:
    """Ranked retrieval results for one question, before any threshold: [(file, page, score)]."""
    question: EvalQuestion
    results: list[tuple[str, int, float]] = field(default_factory=list)

    def kept(self, k: int, min_score: float) -> list[tuple[str, int, float]]:
        """What retrieve() would return with this k and threshold."""
        return [r for r in self.results[:k] if r[2] >= min_score]

    def first_relevant_rank(self, k: int, min_score: float) -> int | None:
        """1-based rank of the first chunk from an expected page, or None if missed."""
        for rank, (source, page, _) in enumerate(self.kept(k, min_score), start=1):
            if (source, page) in self.question.expected:
                return rank
        return None


# ---------- dataset ----------

def load_dataset(path: str | Path) -> tuple[list[Path], list[EvalQuestion]]:
    """Read the JSON question set. Document paths are relative to the project root."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent.parent
    documents = [root / d for d in data["documents"]]
    questions = [
        EvalQuestion(
            id=q["id"],
            question=q["question"],
            category=q["category"],
            expected=frozenset((e["source"], e["page"]) for e in q["expected"]),
            group=q.get("group", ""),
            evidence=tuple(q.get("evidence", [])),
        )
        for q in data["questions"]
    ]
    return documents, questions


# ---------- metrics ----------

def _answerable(runs: list[QuestionRun]) -> list[QuestionRun]:
    return [r for r in runs if r.question.category == "answerable"]


def hit_rate(runs: list[QuestionRun], k: int, min_score: float = -1.0) -> float:
    """Share of answerable questions with an expected page in the kept top-k results."""
    answerable = _answerable(runs)
    hits = sum(r.first_relevant_rank(k, min_score) is not None for r in answerable)
    return hits / len(answerable) if answerable else 0.0


def mrr(runs: list[QuestionRun], k: int, min_score: float = -1.0) -> float:
    """Mean Reciprocal Rank over answerable questions: average of 1/rank (0 if missed)."""
    answerable = _answerable(runs)
    total = 0.0
    for r in answerable:
        rank = r.first_relevant_rank(k, min_score)
        total += 1.0 / rank if rank else 0.0
    return total / len(answerable) if answerable else 0.0


def rejection_rate(runs: list[QuestionRun], category: Category, min_score: float) -> float:
    """Share of questions in `category` for which retrieval returns nothing."""
    selected = [r for r in runs if r.question.category == category]
    rejected = sum(not r.kept(1, min_score) for r in selected)
    return rejected / len(selected) if selected else 0.0


# ---------- running ----------

def build_index(documents: list[Path], embeddings: Embeddings, model_name: str,
                chunk_size: int, chunk_overlap: int, persist_dir: Path) -> VectorStore:
    """Index the documents into a fresh, throw-away vector store (never touches data/chroma)."""
    store = VectorStore(persist_dir, embeddings, embedding_model=model_name, collection_name="eval")
    for doc in documents:
        ingest_pdf(doc, store, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return store


def run_questions(questions: list[EvalQuestion], store: VectorStore, max_k: int) -> list[QuestionRun]:
    """Search every question once, without a threshold."""
    runs = []
    for q in questions:
        hits = store.search(q.question, max_k)
        runs.append(QuestionRun(q, [(d.metadata["source"], d.metadata["page"], round(s, 4)) for d, s in hits]))
    return runs


@dataclass
class ConfigResult:
    chunk_size: int
    chunk_overlap: int
    num_chunks: int
    runs: list[QuestionRun]


def evaluate_chunk_configs(documents: list[Path], questions: list[EvalQuestion], embeddings: Embeddings,
                           model_name: str, chunk_configs: list[tuple[int, int]], max_k: int) -> list[ConfigResult]:
    results = []
    for size, overlap in chunk_configs:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = build_index(documents, embeddings, model_name, size, overlap, Path(tmp))
            results.append(ConfigResult(size, overlap, store.count(), run_questions(questions, store, max_k)))
    return results


def score_gap(runs: list[QuestionRun]) -> tuple[float, float]:
    """(weakest correct match, strongest off-topic match), ignoring any threshold.

    weakest correct = lowest score that an expected page reached across answerable questions
    (-1 if some expected page wasn't retrieved at all). A threshold between the two values
    separates every answerable question from every off-topic one.
    """
    weakest = min(
        (max((s for src, p, s in r.results if (src, p) in r.question.expected), default=-1.0)
         for r in _answerable(runs)),
        default=-1.0,
    )
    strongest_off = max(
        (r.results[0][2] for r in runs if r.question.category == "off_topic" and r.results),
        default=-1.0,
    )
    return weakest, strongest_off


def score(runs: list[QuestionRun], k: int, min_score: float) -> dict[str, float]:
    """All headline metrics for one (chunk setting, k, threshold) combination."""
    hit_k = hit_rate(runs, k, min_score)
    off = rejection_rate(runs, "off_topic", min_score)
    weakest, strongest_off = score_gap(runs)
    return {
        "hit@1": hit_rate(runs, 1, min_score),
        f"hit@{k}": hit_k,
        "mrr": mrr(runs, k, min_score),
        "off_topic_rejected": off,
        "unanswerable_rejected": rejection_rate(runs, "unanswerable", min_score),
        # One number to compare settings: answerable found AND off-topic rejected, weighted equally.
        "balanced": (hit_k + off) / 2,
        # Robustness: distance from the threshold to the nearest mistake (negative = already wrong).
        # Bigger = new phrasings are less likely to fall on the wrong side.
        "margin": min(weakest - min_score, min_score - strongest_off),
    }


# ---------- reporting ----------

def format_table(rows: list[dict], columns: list[str]) -> str:
    """Plain-text table; rates are shown as percentages, MRR and score margins as decimals."""
    def fmt(col: str, value) -> str:
        if isinstance(value, float):
            return f"{value:.3f}" if col in ("mrr", "margin") else f"{value * 100:.0f}%"
        return str(value)

    cells = [[fmt(c, row[c]) for c in columns] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(columns)]
    line = "  ".join(c.rjust(w) for c, w in zip(columns, widths))
    sep = "  ".join("-" * w for w in widths)
    body = ["  ".join(v.rjust(w) for v, w in zip(r, widths)) for r in cells]
    return "\n".join([line, sep, *body])


# ---------- answer evaluation (calls the real LLM; see eval/run_answer_eval.py) ----------
# Retrieval metrics can't catch a model that is GIVEN the right chunks but still says
# "not found" (e.g. "holidays" vs "annual leave"). These checks look at the final answer.

@dataclass(frozen=True)
class AnswerCase:
    id: str
    question: str
    expect_found: bool                       # False -> must reply "not found"
    pages: frozenset[tuple[str, int]]        # an answer must cite at least one of these
    must_contain: tuple[str, ...] = ()       # facts the answer must state (case-insensitive)
    group: str = ""


def load_answer_cases(path: str | Path) -> tuple[list[Path], list[AnswerCase]]:
    """Read the answer-level question set. Document paths are relative to the project root."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent.parent
    cases = [
        AnswerCase(
            id=c["id"],
            question=c["question"],
            expect_found=c["expect_found"],
            pages=frozenset((p["source"], p["page"]) for p in c.get("pages", [])),
            must_contain=tuple(c.get("must_contain", [])),
            group=c.get("group", ""),
        )
        for c in data["cases"]
    ]
    return [root / d for d in data["documents"]], cases


def check_answer(case: AnswerCase, answer) -> list[str]:
    """Problems with one answer ([] = pass). `answer` is a generation.Answer (duck-typed)."""
    if not case.expect_found:
        return [] if not answer.found else [f"should be 'not found' but answered: {answer.answer!r}"]
    if not answer.found:
        return ["said 'not found' although the documents answer it"]
    problems = []
    cited = {(c.source, c.page) for c in answer.citations}
    if case.pages and not cited & case.pages:
        problems.append(f"cites {sorted(cited)}, expected one of {sorted(case.pages)}")
    text = answer.answer.lower()
    problems += [f"missing {fact!r}" for fact in case.must_contain if fact.lower() not in text]
    return problems


# ---------- chunk-level retrieval (step 12) ----------
# Page-level hits can't tell a one-page resume's chunks apart. Here a hit means a kept chunk
# CONTAINS one of the question's evidence phrases - the right chunk, not just the right page.

def _norm(text: str) -> str:
    return " ".join(text.split()).lower()   # PDF line wraps become single spaces


@dataclass
class ChunkRun:
    """Ranked results for one question, before any threshold: [(chunk text, score)]."""
    question: EvalQuestion
    results: list[tuple[str, float]] = field(default_factory=list)

    def is_evidence(self, text: str) -> bool:
        return any(_norm(e) in _norm(text) for e in self.question.evidence)

    def evidence_rank(self, k: int, min_score: float) -> int | None:
        """1-based rank of the first kept chunk containing evidence, or None if missed."""
        kept = [r for r in self.results[:k] if r[1] >= min_score]
        return next((i for i, (text, _) in enumerate(kept, 1) if self.is_evidence(text)), None)

    def evidence_score(self) -> float | None:
        """Best score of any evidence chunk in the results (ignoring k and threshold)."""
        return max((s for text, s in self.results if self.is_evidence(text)), default=None)

    def top_score(self) -> float:
        return self.results[0][1] if self.results else -1.0


def run_chunk_questions(questions: list[EvalQuestion], store: VectorStore, max_k: int) -> list[ChunkRun]:
    """Search every question once, without a threshold, keeping the chunk text."""
    return [ChunkRun(q, [(d.page_content, round(s, 4)) for d, s in store.search(q.question, max_k)])
            for q in questions]


def chunk_metrics(runs: list[ChunkRun], k: int, min_score: float) -> dict[str, float | None]:
    """Right-chunk hit rate and MRR, off-topic/unanswerable rejection, and the score gap."""
    answerable = [r for r in runs if r.question.category == "answerable"]
    off_topic = [r for r in runs if r.question.category == "off_topic"]
    unanswerable = [r for r in runs if r.question.category == "unanswerable"]
    ranks = [r.evidence_rank(k, min_score) for r in answerable]
    evidence_scores = [r.evidence_score() for r in answerable]

    def share(items, ok) -> float | None:
        return sum(map(ok, items)) / len(items) if items else None

    return {
        "questions": len(runs),
        "hit_rate": share(ranks, lambda rank: rank is not None),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks) if ranks else None,
        "off_topic_rejected": share(off_topic, lambda r: r.top_score() < min_score),
        "unanswerable_rejected": share(unanswerable, lambda r: r.top_score() < min_score),
        # weakest right-chunk score vs strongest off-topic score: a MIN_SCORE between them
        # keeps every right chunk and rejects every off-topic question.
        "weakest_evidence": min((s for s in evidence_scores if s is not None), default=None),
        "strongest_off_topic": max((r.top_score() for r in off_topic), default=None),
    }


def answer_metrics(results: list[tuple[AnswerCase, list[str]]]) -> dict[str, float | None]:
    """Share of answerable cases answered correctly, and of 'not found' cases declined."""
    answerable = [p for c, p in results if c.expect_found]
    declines = [p for c, p in results if not c.expect_found]
    return {
        "answer_runs": len(answerable),
        "answer_correct": sum(not p for p in answerable) / len(answerable) if answerable else None,
        "not_found_runs": len(declines),
        "not_found_correct": sum(not p for p in declines) / len(declines) if declines else None,
    }
